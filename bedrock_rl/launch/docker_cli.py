"""Docker CLI operations shared by finite jobs and HTTP services."""

import csv
from io import StringIO
import os
import subprocess
from urllib.parse import urlsplit


def capture(*args, **kwargs):
    try:
        return subprocess.run(["docker", *args], text=True, capture_output=True, **kwargs)
    except FileNotFoundError:
        raise RuntimeError("Install the Docker CLI and start a local Docker engine.") from None


def checked(*args, **kwargs):
    result = capture(*args, **kwargs)
    if result.returncode:
        raise RuntimeError(f"Docker {args[0]} failed: {result.stderr.strip()[-1600:]}")
    return result.stdout.strip()


def check_local_engine():
    host = os.environ.get("DOCKER_HOST")
    if os.environ.get("DOCKER_CONTEXT") or not host:
        host = checked("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
    endpoint = urlsplit(host)
    if endpoint.scheme not in {"unix", "npipe"} and not (
        endpoint.scheme in {"tcp", "http", "https"} and endpoint.hostname in {"127.0.0.1", "localhost", "::1"}
    ):
        raise ValueError("A local Docker context is required for host workspace mounts and loopback ports.")
    return host


def bind_mount(source, target, *, readonly=False):
    fields = ["type=bind", f"source={source}", f"target={target}"]
    if readonly:
        fields.append("readonly")
    mount = StringIO()
    csv.writer(mount).writerow(fields)
    return mount.getvalue().rstrip("\r\n")
