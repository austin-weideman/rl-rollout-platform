"""Where a rollout's sandbox and verifier run. A job picks one backend for all its rollouts."""

from enum import Enum

from .graders import DockerGrader, GraderBackend, LocalGrader, ModalGrader
from .limits import execution_timeout_s
from .sandboxes import DockerSandbox, LocalSandbox, ModalSandbox, SandboxBackend


class Backend(Enum):
    LOCAL = "local"
    DOCKER = "docker"
    MODAL = "modal"


def sandbox_for(backend: Backend, max_turns: int) -> SandboxBackend:
    match backend:
        case Backend.LOCAL:
            return LocalSandbox()
        case Backend.DOCKER:
            return DockerSandbox(execution_timeout_s(max_turns))
        case Backend.MODAL:
            return ModalSandbox(execution_timeout_s(max_turns))


def grader_for(backend: Backend) -> GraderBackend:
    match backend:
        case Backend.LOCAL:
            return LocalGrader()
        case Backend.DOCKER:
            return DockerGrader()
        case Backend.MODAL:
            return ModalGrader()
