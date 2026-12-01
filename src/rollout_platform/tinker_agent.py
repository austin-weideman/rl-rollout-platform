"""An agent whose model is sampled through Tinker, token by token, so a trainer can learn from the rollout.

A model name is `tinker:<sampler>` or `tinker:<sampler>@<checkpoint path>`. The sampler is a Tinker base model name,
optionally with a serving suffix such as `:peft:65536:free`. Needs `uv sync --extra train` and a Tinker login.

Besides the usual trajectory, every turn is written to tokens.jsonl with the exact prompt tokens, the sampled tokens,
and their log-probabilities.
"""

import asyncio
import json
import time
from dataclasses import dataclass
from functools import cache

from .agents import Agent, AgentResult, ModelUnavailable, Trajectory, Usage, truncate
from .environments import Task
from .limits import MAX_OUTPUT_TOKENS_PER_TURN, MODEL_REQUEST_TIMEOUT_S, TINKER_CONTEXT_TOKENS
from .outcome import AgentStop
from .sandboxes import Session

TINKER_PREFIX = "tinker:"
TOKENS_FILE = "tokens.jsonl"
SAMPLING_TEMPERATURE = 1.0


@dataclass(frozen=True)
class TinkerModel:
    sampler: str
    checkpoint: str | None

    @property
    def base_model(self) -> str:
        return self.sampler.split(":")[0]


def parse_model(model: str) -> TinkerModel:
    sampler, _, checkpoint = model.removeprefix(TINKER_PREFIX).partition("@")
    return TinkerModel(sampler, checkpoint or None)


@cache
def _renderer(base_model: str):
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    return renderers.get_renderer(model_info.get_recommended_renderer_name(base_model), get_tokenizer(base_model), model_name=base_model)


_sampling_clients: dict[TinkerModel, asyncio.Task] = {}


async def _sampling_client(model: TinkerModel):
    """One client per model for the whole process. Concurrent rollouts share it."""
    import tinker

    async def create():
        service = tinker.ServiceClient()
        if model.checkpoint:
            return await service.create_sampling_client(model_path=model.checkpoint)
        return await service.create_sampling_client(base_model=model.sampler)

    if model not in _sampling_clients:
        _sampling_clients[model] = asyncio.create_task(create())
    try:
        async with asyncio.timeout(MODEL_REQUEST_TIMEOUT_S):
            return await asyncio.shield(_sampling_clients[model])
    except Exception as e:
        _sampling_clients.pop(model, None)
        raise ModelUnavailable(f"could not reach Tinker for {model.sampler}: {type(e).__name__}: {e}") from e


class TinkerAgent(Agent):
    def __init__(self, model: str, max_turns: int, max_seconds: int):
        self.model = model
        self.tinker_model = parse_model(model)
        self.max_turns = max_turns
        self.max_seconds = max_seconds

    async def _sample(self, client, prompt, stop):
        import tinker

        params = tinker.SamplingParams(max_tokens=MAX_OUTPUT_TOKENS_PER_TURN, temperature=SAMPLING_TEMPERATURE, stop=stop)
        try:
            async with asyncio.timeout(MODEL_REQUEST_TIMEOUT_S):
                return (await client.sample(prompt, num_samples=1, sampling_params=params)).sequences[0]
        except Exception as e:
            raise ModelUnavailable(f"Tinker sampling failed: {type(e).__name__}: {e}") from e

    async def run(self, task: Task, session: Session, trajectory: Trajectory) -> AgentResult:
        from tinker_cookbook.renderers.base import get_text_content

        renderer = await asyncio.to_thread(_renderer, self.tinker_model.base_model)
        client = await _sampling_client(self.tinker_model)
        tokens_log = Trajectory(trajectory.path.with_name(TOKENS_FILE), trajectory.on_write)
        messages = renderer.create_conversation_prefix_with_tools(await session.schemas(), task.system_prompt)
        messages.append({"role": "user", "content": task.instruction})
        trajectory.log("start", model=self.model, system=task.system_prompt, instruction=task.instruction)
        usage, tool_call_count, started = Usage(), 0, time.monotonic()
        for turn in range(1, self.max_turns + 1):
            if time.monotonic() - started > self.max_seconds:
                return AgentResult(AgentStop.TIME_LIMIT, turn - 1, tool_call_count, usage=usage)
            prompt = renderer.build_generation_prompt(messages)
            if prompt.length + MAX_OUTPUT_TOKENS_PER_TURN > TINKER_CONTEXT_TOKENS:
                return AgentResult(AgentStop.CONTEXT_LIMIT, turn - 1, tool_call_count, usage=usage)
            sequence = await self._sample(client, prompt, renderer.get_stop_sequences())
            message, termination = renderer.parse_response(sequence.tokens)
            usage.input_tokens += prompt.length
            usage.output_tokens += len(sequence.tokens)
            tokens_log.log("turn", turn=turn, prompt_tokens=prompt.to_ints(), sampled_tokens=list(sequence.tokens),
                           logprobs=list(sequence.logprobs), stop_reason=str(sequence.stop_reason))
            tool_calls = list(message.get("tool_calls") or [])
            unparsed = list(message.get("unparsed_tool_calls") or [])
            text = get_text_content(message)
            trajectory.log("model_output", turn=turn, content=text, termination=str(termination), unparsed_tool_calls=len(unparsed),
                           tool_calls=[{"id": c.id, "name": c.function.name, "arguments": c.function.arguments} for c in tool_calls],
                           usage={"prompt_tokens": prompt.length, "completion_tokens": len(sequence.tokens)})
            messages.append(message)
            if not tool_calls:
                return AgentResult(AgentStop.FINISHED, turn, tool_call_count, text, usage)
            for tool_call in tool_calls:
                tool_call_count += 1
                try:
                    response = await session.call(tool_call.function.name, json.loads(tool_call.function.arguments or "{}"))
                except json.JSONDecodeError as e:
                    response = {"ok": False, "error": {"kind": "invalid_json", "message": str(e)}}
                content = truncate(json.dumps(response["result"] if response["ok"] else {"error": response["error"]}))
                trajectory.log("tool_result", turn=turn, call_id=tool_call.id, name=tool_call.function.name, ok=response["ok"],
                               content=content)
                messages.append({"role": "tool", "content": content, "tool_call_id": tool_call.id, "name": tool_call.function.name})
        return AgentResult(AgentStop.MAX_TURNS, self.max_turns, tool_call_count, usage=usage)
