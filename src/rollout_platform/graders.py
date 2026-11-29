"""Runs the verifier in its own process or container, after the agent's sandbox is gone."""

import asyncio
import json
import sys
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import modal

from .cloud.names import APP_NAME, GRADER_IMAGE

VERIFIER_IMAGE = "rl-rollout-platform-grader:latest"
UNGRADABLE_EXIT_CODE = 2
GRADER_TIMEOUT_S = 120
GRADING_DIR = "/grading"


class GraderFault(Exception):
    """The verifier could not produce a grade. An infrastructure failure, never a score of 0."""


@dataclass(frozen=True)
class VerifierRun:
    returncode: int
    stdout: str
    stderr: str


def _verifier_args(key_path: str, database_path: str, naive: bool) -> list[str]:
    return ["--answer-key", key_path, "--final-database", database_path] + (["--naive"] if naive else [])


class GraderBackend(ABC):
    async def grade(self, answer_key: dict, final_database: Path, naive: bool = False) -> dict:
        try:
            async with asyncio.timeout(GRADER_TIMEOUT_S):
                result = await self._run(json.dumps(answer_key), final_database, naive)
        except TimeoutError as e:
            raise GraderFault(f"verifier did not finish within {GRADER_TIMEOUT_S}s") from e
        if result.returncode == UNGRADABLE_EXIT_CODE:
            raise GraderFault(f"ungradable output: {result.stdout.strip()}")
        if result.returncode != 0:
            raise GraderFault(f"verifier crashed: {result.stderr.strip()[-500:]}")
        return json.loads(result.stdout)

    @abstractmethod
    async def _run(self, answer_key_json: str, final_database: Path, naive: bool) -> VerifierRun: ...


async def _run_process(*command: str) -> VerifierRun:
    process = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        stdout, stderr = await process.communicate()
    except BaseException:
        if process.returncode is None:
            process.kill()
        raise
    return VerifierRun(process.returncode, stdout.decode(), stderr.decode())


class LocalGrader(GraderBackend):
    async def _run(self, answer_key_json: str, final_database: Path, naive: bool) -> VerifierRun:
        with tempfile.TemporaryDirectory(prefix="helpdesk-grade-") as temp_dir:
            key_path = Path(temp_dir) / "answer_key.json"
            key_path.write_text(answer_key_json)
            return await _run_process(sys.executable, "-m", "helpdesk_grader",
                                      *_verifier_args(str(key_path), str(final_database), naive))


class DockerGrader(GraderBackend):
    async def _run(self, answer_key_json: str, final_database: Path, naive: bool) -> VerifierRun:
        with tempfile.TemporaryDirectory(prefix="helpdesk-grade-", dir=final_database.parent) as temp_dir:
            key_path = Path(temp_dir) / "answer_key.json"
            key_path.write_text(answer_key_json)
            return await _run_process(
                "docker", "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--memory", "512m",
                "-v", f"{key_path.resolve()}:{GRADING_DIR}/answer_key.json:ro",
                "-v", f"{final_database.resolve()}:{GRADING_DIR}/final.db:ro",
                VERIFIER_IMAGE, "python", "-m", "helpdesk_grader",
                *_verifier_args(f"{GRADING_DIR}/answer_key.json", f"{GRADING_DIR}/final.db", naive),
            )


class ModalGrader(GraderBackend):
    """A separate Modal Sandbox with networking blocked, holding only the grader package and its two inputs."""

    async def _run(self, answer_key_json: str, final_database: Path, naive: bool) -> VerifierRun:
        try:
            sandbox = await modal.Sandbox.create.aio(
                "sleep", "infinity",
                app=await modal.App.lookup.aio(APP_NAME, create_if_missing=True),
                image=modal.Image.from_name(GRADER_IMAGE),
                block_network=True,
                timeout=GRADER_TIMEOUT_S + 60,
                cpu=0.5,
                memory=1024,
            )
        except modal.exception.Error as e:
            raise GraderFault(f"grader sandbox create failed: {type(e).__name__}: {e}") from e
        try:
            await sandbox.filesystem.write_text.aio(answer_key_json, f"{GRADING_DIR}/answer_key.json")
            await sandbox.filesystem.write_bytes.aio(final_database.read_bytes(), f"{GRADING_DIR}/final.db")
            process = await sandbox.exec.aio("python", "-m", "helpdesk_grader",
                                             *_verifier_args(f"{GRADING_DIR}/answer_key.json", f"{GRADING_DIR}/final.db", naive))
            returncode = await process.wait.aio()
            return VerifierRun(returncode, await process.stdout.read.aio(), await process.stderr.read.aio())
        except modal.exception.Error as e:
            raise GraderFault(f"grader sandbox failed: {type(e).__name__}: {e}") from e
        finally:
            await asyncio.shield(sandbox.terminate.aio())
