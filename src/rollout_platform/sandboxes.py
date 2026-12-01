"""Sandboxes that run an environment's tool server for one rollout execution.

DockerSandbox and ModalSandbox are real boundaries: no network and only the environment's world package in the image.
LocalSandbox runs the same server as a plain subprocess for fast development.
"""

import asyncio
import json
import sys
import tempfile
import uuid
from abc import ABC, abstractmethod
from pathlib import Path

import modal

from .cloud.names import APP_NAME
from .environments import Environment, ImageRole
from .limits import TOOL_CALL_TIMEOUT_S

STATE_PATH_IN_SANDBOX = "/data/state"
LOCAL_STATE_FILE = "state"
STREAM_LIMIT_BYTES = 16 * 1024 * 1024


def _server_command(environment: Environment) -> tuple[str, ...]:
    return ("python", "-m", environment.world_module, "--state", STATE_PATH_IN_SANDBOX)


class SandboxFault(Exception):
    """Our infrastructure broke. Never the agent's fault, never scored."""


class Session(ABC):
    """A running tool server holding one rollout's world state."""

    def __init__(self):
        self.next_sequence_number = 1

    @abstractmethod
    async def _send(self, line: str) -> None: ...

    @abstractmethod
    async def _receive(self) -> str: ...

    async def _request(self, request: dict) -> dict:
        try:
            async with asyncio.timeout(TOOL_CALL_TIMEOUT_S):
                await self._send(json.dumps(request) + "\n")
                line = await self._receive()
        except TimeoutError as e:
            raise SandboxFault(f"tool server did not answer within {TOOL_CALL_TIMEOUT_S}s") from e
        except (OSError, modal.exception.Error) as e:
            raise SandboxFault(f"tool server pipe failed: {type(e).__name__}: {e}") from e
        if not line:
            raise SandboxFault("tool server exited")
        response = json.loads(line)
        if response.get("server_fault"):
            raise SandboxFault(f"tool server fault: {response['error']}")
        return response

    async def schemas(self) -> list[dict]:
        return (await self._request({"operation": "schemas"}))["result"]

    async def call(self, tool: str, args: dict) -> dict:
        """Runs one tool call. Returns {"ok": True, "result": ...} or {"ok": False, "error": {...}}."""
        sequence_number = self.next_sequence_number
        self.next_sequence_number += 1
        return await self._request({"operation": "call", "sequence_number": sequence_number, "tool": tool, "args": args})

    @abstractmethod
    async def export(self) -> bytes:
        """Stops the server and returns the final state file."""

    @abstractmethod
    async def destroy(self) -> None: ...


class SandboxBackend(ABC):
    @abstractmethod
    async def start(self, environment: Environment, starting_state: bytes) -> Session: ...


async def _run(*command: str, stdin: bytes | None = None) -> bytes:
    process = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                   stderr=asyncio.subprocess.PIPE)
    stdout, stderr = await process.communicate(stdin)
    if process.returncode != 0:
        raise SandboxFault(f"{' '.join(command[:3])} failed: {stderr.decode(errors='replace')[-500:]}")
    return stdout


class ProcessSession(Session):
    """A tool server reached through a local process's stdin and stdout."""

    def __init__(self, process: asyncio.subprocess.Process):
        super().__init__()
        self.process = process

    async def _send(self, line: str) -> None:
        self.process.stdin.write(line.encode())
        await self.process.stdin.drain()

    async def _receive(self) -> str:
        return (await self.process.stdout.readline()).decode()

    async def stop_server(self) -> None:
        if self.process.returncode is None:
            self.process.stdin.close()
            try:
                await asyncio.wait_for(self.process.wait(), 10)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()

    async def kill_server(self) -> None:
        if self.process.returncode is None:
            self.process.kill()
            await self.process.wait()


async def _start_server(*command: str) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                limit=STREAM_LIMIT_BYTES)


class LocalSession(ProcessSession):
    def __init__(self, process: asyncio.subprocess.Process, workdir: tempfile.TemporaryDirectory):
        super().__init__(process)
        self.workdir = workdir

    async def export(self) -> bytes:
        await self.stop_server()
        return (Path(self.workdir.name) / LOCAL_STATE_FILE).read_bytes()

    async def destroy(self) -> None:
        await self.kill_server()
        self.workdir.cleanup()


class LocalSandbox(SandboxBackend):
    async def start(self, environment: Environment, starting_state: bytes) -> Session:
        workdir = tempfile.TemporaryDirectory(prefix=f"{environment.name}-sandbox-")
        state_path = Path(workdir.name) / LOCAL_STATE_FILE
        state_path.write_bytes(starting_state)
        process = await _start_server(sys.executable, "-m", environment.world_module, "--state", str(state_path))
        return LocalSession(process, workdir)


class DockerSession(ProcessSession):
    def __init__(self, process: asyncio.subprocess.Process, container: str):
        super().__init__(process)
        self.container = container

    async def export(self) -> bytes:
        await self.stop_server()
        return await _run("docker", "exec", self.container, "cat", STATE_PATH_IN_SANDBOX)

    async def destroy(self) -> None:
        await self.kill_server()
        await _remove_container(self.container)


async def _remove_container(container: str) -> None:
    process = await asyncio.create_subprocess_exec("docker", "rm", "-f", container, stdout=asyncio.subprocess.DEVNULL,
                                                   stderr=asyncio.subprocess.DEVNULL)
    await process.wait()


class DockerSandbox(SandboxBackend):
    """A container that removes itself after timeout_s, even if the process that started it dies."""

    def __init__(self, timeout_s: int):
        self.timeout_s = timeout_s

    async def start(self, environment: Environment, starting_state: bytes) -> Session:
        container = f"{environment.name}-sandbox-{uuid.uuid4().hex[:12]}"
        try:
            await _run("docker", "run", "-d", "--rm", "--name", container, "--network", "none", "--memory", "256m",
                       "--cpus", "0.5", "--pids-limit", "64", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                       environment.docker_image(ImageRole.WORLD), "sleep", str(self.timeout_s))
            await _run("docker", "exec", "-i", container, "sh", "-c", f"cat > {STATE_PATH_IN_SANDBOX}", stdin=starting_state)
            process = await _start_server("docker", "exec", "-i", container, *_server_command(environment))
        except BaseException:
            await asyncio.shield(_remove_container(container))
            raise
        return DockerSession(process, container)


class ModalSession(Session):
    def __init__(self, sandbox: modal.Sandbox, process):
        super().__init__()
        self.sandbox = sandbox
        self.process = process
        self.lines = aiter(process.stdout)

    async def _send(self, line: str) -> None:
        self.process.stdin.write(line)
        await self.process.stdin.drain.aio()

    async def _receive(self) -> str:
        return await anext(self.lines, "")

    async def export(self) -> bytes:
        try:
            self.process.stdin.write_eof()
            await self.process.stdin.drain.aio()
            async with asyncio.timeout(30):
                await self.process.wait.aio()
            return await self.sandbox.filesystem.read_bytes.aio(STATE_PATH_IN_SANDBOX)
        except (TimeoutError, modal.exception.Error) as e:
            raise SandboxFault(f"export failed: {type(e).__name__}: {e}") from e

    async def destroy(self) -> None:
        await asyncio.shield(self.sandbox.terminate.aio())


class ModalSandbox(SandboxBackend):
    """A Modal Sandbox with networking blocked. The agent loop stays outside it."""

    def __init__(self, timeout_s: int):
        self.timeout_s = timeout_s

    async def start(self, environment: Environment, starting_state: bytes) -> Session:
        try:
            sandbox = await modal.Sandbox.create.aio(
                "sleep", "infinity",
                app=await modal.App.lookup.aio(APP_NAME, create_if_missing=True),
                image=modal.Image.from_name(environment.modal_image(ImageRole.WORLD)),
                block_network=True,
                timeout=self.timeout_s,
                cpu=0.25,
                memory=512,
            )
        except modal.exception.Error as e:
            raise SandboxFault(f"sandbox create failed: {type(e).__name__}: {e}") from e
        try:
            await sandbox.filesystem.write_bytes.aio(starting_state, STATE_PATH_IN_SANDBOX)
            process = await sandbox.exec.aio(*_server_command(environment), bufsize=1)
        except BaseException as e:
            await asyncio.shield(sandbox.terminate.aio())
            if isinstance(e, modal.exception.Error):
                raise SandboxFault(f"sandbox setup failed: {type(e).__name__}: {e}") from e
            raise
        return ModalSession(sandbox, process)
