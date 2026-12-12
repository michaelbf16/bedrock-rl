"""Run an HTTP service in a short-lived local Docker container."""

from contextlib import closing, contextmanager
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import secrets
from threading import Lock
import time
from uuid import uuid4

from bedrock_rl.config.runtime import HTTPServiceSpec
from bedrock_rl.launch import docker_cli


_BUILD_LOCK = Lock()
_IDENTITY_HEADER = "X-Verified-User-Data"


def _image(spec, platform_args):
    if not spec.packages and not spec.python_version:
        return spec.image
    # Only this Dockerfile goes to the build daemon. Runtime mounts never enter image layers.
    lines = ["ARG BASE_IMAGE", "FROM ${BASE_IMAGE}"]
    if spec.packages:
        if not all(re.fullmatch(r"[a-z0-9][a-z0-9.+:=~_-]*", package) for package in spec.packages):
            raise ValueError("invalid Debian package name")
        lines.append("RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y "
                     "--no-install-recommends " + " ".join(spec.packages) + " && rm -rf /var/lib/apt/lists/*")
    if spec.python_version:
        if not re.fullmatch(r"3\.\d+(?:\.\d+)?", spec.python_version):
            raise ValueError("python_version must be a numeric Python 3 version")
        lines.extend([
            "COPY --from=ghcr.io/astral-sh/uv:0.11.1 /uv /usr/local/bin/uv",
            "RUN UV_PYTHON_INSTALL_DIR=/opt/bedrock-python UV_PYTHON_BIN_DIR=/usr/local/bin "
            f"uv python install --default {spec.python_version} && rm /usr/local/bin/uv",
        ])
    dockerfile = "\n".join(lines) + "\n"
    digest = sha256(json.dumps([spec.image, platform_args, dockerfile]).encode()).hexdigest()
    image = "bedrock-rl-service:" + digest[:24]
    with _BUILD_LOCK:
        if docker_cli.capture("image", "inspect", image).returncode:
            docker_cli.checked("build", "--quiet", *platform_args, "--tag", image,
                     "--build-arg", "BASE_IMAGE=" + spec.image, "-", input=dockerfile)
    return image


@contextmanager
def docker_sandbox_service(spec: HTTPServiceSpec):
    """Yield (loopback URL, request headers) and remove the container on exit.

    Service images must supply the standard Linux timeout program. Its deadline
    remains in force if the coordinating process exits without running cleanup.
    """
    docker_cli.check_local_engine()
    platform_args = ["--platform", spec.platform] if spec.platform else []
    image = _image(spec, platform_args)
    container = "bedrock-service-" + uuid4().hex
    args = ["run", "--detach", "--rm", "--init", "--name", container, *platform_args,
            "--cpus", str(spec.cpu), "--memory", f"{spec.memory_mb}m",
            "--publish", f"127.0.0.1::{spec.port}/tcp"]
    for local, remote in spec.mounts:
        source = Path(local).resolve(strict=True)
        if not source.is_file() or not remote.startswith("/"):
            raise ValueError("Docker mounts require a local file and an absolute container target.")
        args.extend(["--mount", docker_cli.bind_mount(source, remote, readonly=True)])
    env = None
    headers = {}
    if spec.identity_env:
        nonce = secrets.token_urlsafe(32)
        env = {**os.environ, spec.identity_env: nonce, spec.identity_env + "_HEADER": _IDENTITY_HEADER}
        args.extend(["--env", spec.identity_env, "--env", spec.identity_env + "_HEADER"])
        headers[_IDENTITY_HEADER] = json.dumps(nonce)
    # The image's default entrypoint must not reinterpret this workload's argv.
    args.extend(["--entrypoint", "timeout", image, "-k", "5", str(spec.timeout), *spec.command])
    started = False
    try:
        docker_cli.checked(*args, env=env)
        started = True
        mapping = docker_cli.checked("port", container, f"{spec.port}/tcp")
        port = re.fullmatch(r"127\.0\.0\.1:(\d+)", mapping)
        if port is None:
            raise RuntimeError("Docker did not publish the requested port exclusively on IPv4 loopback.")
        port_number = int(port.group(1))
        deadline = time.monotonic() + min(spec.timeout, spec.startup_timeout)
        while time.monotonic() < deadline:
            if docker_cli.capture("inspect", "--format", "{{.State.Running}}", container).stdout.strip() != "true":
                raise RuntimeError("Docker service exited before its port was ready.")
            try:
                # A Docker port forwarder can accept TCP before the service listens.
                # Any HTTP status, including 401 or 405, proves the application answered.
                with closing(HTTPConnection("127.0.0.1", port_number, timeout=1)) as probe:
                    probe.request("HEAD", "/")
                    probe.getresponse().close()
                break
            except (OSError, HTTPException):
                time.sleep(0.2)
        else:
            raise TimeoutError("Docker service startup timed out.")
        yield f"http://127.0.0.1:{port_number}", headers
    finally:
        # A cancelled docker run can still have created its uniquely named container.
        result = docker_cli.capture("rm", "--force", container)
        if started and result.returncode and "no such container" not in result.stderr.lower():
            raise RuntimeError(f"Cannot remove Docker container {container}: {result.stderr.strip()}")
