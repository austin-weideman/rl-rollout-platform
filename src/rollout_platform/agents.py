"""Agents that drive a rollout from outside the sandbox. They reach the helpdesk only through Session.call."""

import asyncio
import json
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import openai

from helpdesk_tasks.task import ScriptedActionFailed, ToolCaller

from .limits import MAX_TOOL_RESULT_CHARS
from .outcome import AgentStop
from .sandboxes import Session

GATEWAY_URL = "https://ai-gateway.vercel.sh/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"

SYSTEM_PROMPT = """You are an operations assistant on the customer support team at Acme Cloud, a software company.
You work inside the helpdesk only through the tools provided. Company policies and procedures are in the knowledge base.
Complete the request fully and carefully. When you are done, reply with a short summary of what you did."""


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""
    input: float
    output: float
    cached_input: float


PRICES = {
    "deepseek/deepseek-v4.1-flash": Price(0.30, 1.20, 0.007),
    "deepseek/deepseek-v4-flash": Price(0.13, 0.26, 0.028),
    "zai/glm-5.3-flash": Price(0.15, 0.50, 0.03),
}


class ModelUnavailable(Exception):
    """The model API failed after retries. An infrastructure failure."""


@dataclass
class Usage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class AgentResult:
    stop: AgentStop
    turns: int
    tool_calls: int
    final_message: str = ""
    usage: Usage = field(default_factory=Usage)


class Trajectory:
    """Append-only JSON-lines log of everything that happened in a rollout execution."""

    def __init__(self, path: Path, on_write: Callable[[], None] = lambda: None):
        self.path = path
        self.on_write = on_write
        self.sequence_number = 0

    def log(self, kind: str, **data) -> None:
        self.sequence_number += 1
        with self.path.open("a") as f:
            f.write(json.dumps({"sequence_number": self.sequence_number, "kind": kind, "t": round(time.time(), 3), **data}) + "\n")
        self.on_write()


class Agent(ABC):
    @abstractmethod
    async def run(self, instruction: str, session: Session, trajectory: Trajectory) -> AgentResult: ...


def _truncate(text: str) -> str:
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    return text[:MAX_TOOL_RESULT_CHARS] + f"... [truncated {len(text) - MAX_TOOL_RESULT_CHARS} characters]"


class LLMAgent(Agent):
    def __init__(self, model: str, max_turns: int, max_seconds: int, max_retries: int = 5):
        self.model = model
        self.max_turns = max_turns
        self.max_seconds = max_seconds
        self.max_retries = max_retries
        self.price = PRICES.get(model)
        self.client = openai.AsyncOpenAI(api_key=os.environ["AI_GATEWAY_API_KEY"], base_url=GATEWAY_URL,
                                         max_retries=0, timeout=180)

    async def _complete(self, messages: list[dict], tools: list[dict]):
        for attempt in range(self.max_retries):
            try:
                return await self.client.chat.completions.create(model=self.model, messages=messages, tools=tools)
            except (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError,
                    openai.InternalServerError) as e:
                if attempt == self.max_retries - 1:
                    raise ModelUnavailable(f"{type(e).__name__}: {e}") from e
                await asyncio.sleep(2 ** attempt * 3)
            except openai.APIStatusError as e:
                raise ModelUnavailable(f"{type(e).__name__}: {e}") from e

    def _add_usage(self, usage: Usage, raw) -> None:
        if raw is None:
            return
        details = getattr(raw, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        usage.input_tokens += raw.prompt_tokens
        usage.cached_input_tokens += cached
        usage.output_tokens += raw.completion_tokens
        if self.price:
            usage.cost_usd += ((raw.prompt_tokens - cached) * self.price.input + cached * self.price.cached_input
                               + raw.completion_tokens * self.price.output) / 1e6

    async def run(self, instruction: str, session: Session, trajectory: Trajectory) -> AgentResult:
        tools = [{"type": "function", "function": s} for s in await session.schemas()]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}]
        trajectory.log("start", model=self.model, system=SYSTEM_PROMPT, instruction=instruction)
        usage, tool_call_count, started = Usage(), 0, time.monotonic()
        for turn in range(1, self.max_turns + 1):
            if time.monotonic() - started > self.max_seconds:
                return AgentResult(AgentStop.TIME_LIMIT, turn - 1, tool_call_count, usage=usage)
            response = await self._complete(messages, tools)
            self._add_usage(usage, response.usage)
            message = response.choices[0].message
            tool_calls = message.tool_calls or []
            trajectory.log("model_output", turn=turn, content=message.content,
                           tool_calls=[{"id": tool_call.id, "name": tool_call.function.name, "arguments": tool_call.function.arguments}
                                       for tool_call in tool_calls],
                           usage=response.usage.model_dump() if response.usage else None)
            assistant = {"role": "assistant", "content": message.content or ""}
            if tool_calls:
                assistant["tool_calls"] = [{"id": tool_call.id, "type": "function",
                                            "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments}}
                                           for tool_call in tool_calls]
            messages.append(assistant)
            if not tool_calls:
                return AgentResult(AgentStop.FINISHED, turn, tool_call_count, message.content or "", usage)
            for tool_call in tool_calls:
                tool_call_count += 1
                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                    response_body = await session.call(tool_call.function.name, args)
                except json.JSONDecodeError as e:
                    response_body = {"ok": False, "error": {"kind": "invalid_json", "message": str(e)}}
                content = _truncate(json.dumps(response_body["result"] if response_body["ok"] else
                                               {"error": response_body["error"]}))
                trajectory.log("tool_result", turn=turn, call_id=tool_call.id, name=tool_call.function.name, ok=response_body["ok"],
                               content=content)
                messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": content})
        return AgentResult(AgentStop.MAX_TURNS, self.max_turns, tool_call_count, usage=usage)


class ScriptedAgent(Agent):
    """Replays a fixed solution through the same session interface an LLM agent uses."""

    def __init__(self, name: str, script):
        self.name = name
        self.script = script

    async def run(self, instruction: str, session: Session, trajectory: Trajectory) -> AgentResult:
        trajectory.log("start", agent=self.name, instruction=instruction)
        tool_call_count = 0
        loop = asyncio.get_running_loop()

        def call(tool: str, args: dict) -> dict:
            nonlocal tool_call_count
            tool_call_count += 1
            response = asyncio.run_coroutine_threadsafe(session.call(tool, args), loop).result()
            trajectory.log("tool_result", name=tool, args=args, ok=response["ok"],
                           content=response["result"] if response["ok"] else response["error"])
            if not response["ok"]:
                raise ScriptedActionFailed(f"{tool}({args}) failed: {response['error']}")
            return response["result"]

        caller: ToolCaller = call
        await asyncio.to_thread(self.script, caller)
        return AgentResult(AgentStop.FINISHED, 1, tool_call_count)
