"""Publishes the sandbox images and the app's secret, then deploys the app."""

import modal
from dotenv import dotenv_values

from .modal_app import REPO_ROOT, app
from .names import APP_NAME, GRADER_IMAGE, SECRET_NAME, WORLD_IMAGE

SECRET_KEYS = ("DATABASE_URL", "AI_GATEWAY_API_KEY", "WEB_PASSWORD")


def deploy() -> None:
    env = dotenv_values(REPO_ROOT / ".env")
    missing = [key for key in SECRET_KEYS if not env.get(key)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in .env before deploying.")
    values = {key: env[key] for key in SECRET_KEYS}
    with modal.enable_output():
        for name, dockerfile in ((WORLD_IMAGE, "world.Dockerfile"), (GRADER_IMAGE, "grader.Dockerfile")):
            image = modal.Image.from_dockerfile(REPO_ROOT / "docker" / dockerfile, context_dir=REPO_ROOT)
            image.build()
            image.publish(name)
        modal.Secret.objects.create(SECRET_NAME, values, allow_existing=True)
        modal.Secret.from_name(SECRET_NAME).update(values)
        app.deploy(name=APP_NAME)
