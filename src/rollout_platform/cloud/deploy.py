"""Publishes the sandbox images and the app's secret, then deploys the app."""

import tempfile
from pathlib import Path

import modal
from dotenv import dotenv_values

from .. import registry
from ..environments import ImageRole
from .modal_app import REPO_ROOT, app
from .names import APP_NAME, SECRET_NAME

PACKAGE_ARGUMENT = "PACKAGE"
SECRET_KEYS = ("DATABASE_URL", "AI_GATEWAY_API_KEY", "WEB_PASSWORD", "TINKER_API_KEY")


def _dockerfile_for(role: ImageRole, package: str, directory: Path) -> Path:
    """Modal reads COPY sources from the Dockerfile text, so the package build argument is filled in before the build."""
    text = (REPO_ROOT / "docker" / f"{role.value}.Dockerfile").read_text()
    path = directory / f"{package}.{role.value}.Dockerfile"
    path.write_text(text.replace(f"ARG {PACKAGE_ARGUMENT}\n", "").replace(f"${{{PACKAGE_ARGUMENT}}}", package))
    return path


def deploy() -> None:
    env = dotenv_values(REPO_ROOT / ".env")
    missing = [key for key in SECRET_KEYS if not env.get(key)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in .env before deploying.")
    values = {key: env[key] for key in SECRET_KEYS}
    with modal.enable_output():
        with tempfile.TemporaryDirectory() as temp_dir:
            for environment in registry.environments().values():
                for role in ImageRole:
                    image = modal.Image.from_dockerfile(_dockerfile_for(role, environment.package(role), Path(temp_dir)),
                                                        context_dir=REPO_ROOT)
                    image.build()
                    image.publish(environment.modal_image(role))
        modal.Secret.objects.create(SECRET_NAME, values, allow_existing=True)
        modal.Secret.from_name(SECRET_NAME).update(values)
        app.deploy(name=APP_NAME)
