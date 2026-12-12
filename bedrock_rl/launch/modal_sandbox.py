"""Provision an ephemeral CPU HTTP service behind authenticated Modal Sandbox Connect."""

import json
import secrets
from contextlib import contextmanager

from bedrock_rl.config.runtime import HTTPServiceSpec


def prepare_modal_service(spec: HTTPServiceSpec):
    """Resolve the image and its private mounts once for a job's episode containers."""
    import modal

    if spec.platform not in (None, "linux/amd64"):
        raise ValueError("Modal CPU sandboxes require linux/amd64")
    image = modal.Image.from_registry(spec.image, add_python=spec.python_version)
    if spec.packages:
        image = image.apt_install(*spec.packages)
    for local, remote in spec.mounts:
        image = image.add_local_file(local, remote, copy=False)
    app = modal.App.lookup(spec.app_name, create_if_missing=True)
    image.build(app)

    @contextmanager
    def open_service():
        nonce = secrets.token_urlsafe(32) if spec.identity_env else None
        sandbox = modal.Sandbox.create(
            *spec.command, app=app, image=image, cpu=(spec.cpu, spec.cpu),
            memory=(spec.memory_mb, spec.memory_mb), timeout=spec.timeout,
            readiness_probe=modal.Probe.with_tcp(spec.port, interval_ms=500),
            env={spec.identity_env: nonce, spec.identity_env + "_HEADER": "X-Verified-User-Data"}
                if nonce is not None else {},
        )
        try:
            print(f"Starting HTTP service in Modal sandbox {sandbox.object_id}", flush=True)
            sandbox.wait_until_ready(timeout=min(spec.startup_timeout, spec.timeout))
            credentials = sandbox.create_connect_token(
                port=spec.port, user_metadata=json.dumps(nonce) if nonce is not None else None)
            yield credentials.url.rstrip("/"), {"Authorization": "Bearer " + credentials.token}
        finally:
            sandbox.terminate(wait=True)

    return open_service


@contextmanager
def modal_sandbox_service(spec: HTTPServiceSpec):
    """Yield the HTTPS URL and bearer token for a standalone service."""
    with prepare_modal_service(spec)() as (url, headers):
        yield url, headers["Authorization"].removeprefix("Bearer ")
