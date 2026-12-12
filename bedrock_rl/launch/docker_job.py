"""Run a finite command in a fresh Docker container with a persistent workspace."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from bedrock_rl.config.runtime import ContainerJob
from bedrock_rl.launch import _interrupt_on_termination, docker_cli


class _Stopped(Exception):
    def __init__(self, code):
        self.code = code


def _remaining(job, deadline):
    if job.cancel is not None and job.cancel.is_set():
        raise _Stopped(130)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _Stopped(124)
    return remaining


def _invoke(args, job, deadline, *, environment=None, stdout=None, attached=None):
    _remaining(job, deadline)
    # Let the coordinator forward SIGINT to the owned container and wait for its exit.
    docker = shutil.which("docker")
    if not docker:
        raise RuntimeError("Install the Docker CLI and start a local Docker engine.")
    process = subprocess.Popen([docker, *args], env=environment, stdout=stdout, start_new_session=True)
    try:
        while True:
            remaining = _remaining(job, deadline)
            try:
                code = process.wait(timeout=min(remaining, 0.2) if job.cancel is not None else remaining)
                return code if code >= 0 else 128 - code
            except subprocess.TimeoutExpired:
                continue
    except (KeyboardInterrupt, _Stopped) as exc:
        code = exc.code if isinstance(exc, _Stopped) else 130
        if attached and process.poll() is None:
            docker_cli.capture("kill", "--signal", "INT" if code == 130 else "TERM", attached)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        raise _Stopped(code) from None
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def scheduled_gpu():
    """Restrict Docker to the host allocation before CUDA renumbers devices."""
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return "any"
    devices = [part.strip() for part in mask.split(",")]
    if not all(re.fullmatch(r"(?:[0-9]+|(?:GPU|MIG)-[\w./-]+)", device) for device in devices):
        raise ValueError("CUDA_VISIBLE_DEVICES must name allocated GPUs, or select them with --job-gpu")
    return "device=" + ",".join(devices)


def _gpu_request(gpu):
    if gpu in {"any", "all"}:
        return "all"
    if re.fullmatch(r"[1-9]\d*", gpu):
        return gpu
    if re.fullmatch(r"device=[\w./:-]+(?:,[\w./:-]+)*", gpu):
        # Docker parses this single argv element as a CSV list of options.
        return f'"{gpu}"' if "," in gpu else gpu
    raise ValueError("Docker --gpu accepts any, a local GPU count, or device=0,1 (or device UUIDs).")


def _stock_user(environment):
    if sys.platform != "linux" or os.getuid() == 0:
        return []
    options = json.loads(docker_cli.checked("info", "--format", "{{json .SecurityOptions}}")) or []
    security = {item.split(",")[0] for item in options}
    if "name=rootless" in security:
        # Root in a rootless Docker container already maps to the invoking host user.
        return []
    environment.setdefault("HOME", "/tmp")
    args = ["--user", f"{os.getuid()}:{os.getgid()}"]
    if "name=userns" in security:
        # Match the host workspace owner even on engines with default UID remapping.
        args.append("--userns=host")
    return args


@_interrupt_on_termination()
def run_docker_job(job: ContainerJob) -> int:
    """Stream job output, returning its exit status, 124 on timeout, or 130 on interruption."""
    if job.cancel is not None and job.cancel.is_set():
        return 130
    source = job.source_root if not job.image else None
    docker_host = docker_cli.check_local_engine()
    workspace = Path(job.workspace).resolve(strict=True)
    gpu = _gpu_request(job.gpu) if job.gpu is not None else None
    environment = job.environment
    deadline = time.monotonic() + job.timeout
    container = "bedrock-job-" + uuid4().hex
    attempted = created = False
    # The stock GPU target pins Linux x86_64 accelerator wheels.
    platform = ["--platform", "linux/amd64"] if not job.image and job.target == "gpu" else []
    try:
        image = job.image
        if not image:
            dockerfile = source / "Dockerfile"
            pin_path = source / "patches" / "netherite" / "PINNED_SHA"
            if not dockerfile.is_file() or not pin_path.is_file():
                raise ValueError("Choose a Bedrock checkout with Dockerfile and patches/netherite/PINNED_SHA, or supply an image.")
            pin = pin_path.read_text().strip()
            if not re.fullmatch(r"[0-9a-fA-F]{40}", pin):
                raise ValueError("Invalid Netherite Git revision in patches/netherite/PINNED_SHA")
            # Docker keys layers by source content, including uncommitted changes.
            # The immutable ID belongs to this build even when jobs build concurrently.
            with TemporaryDirectory() as temp:
                iid = Path(temp) / "image-id"
                code = _invoke(["build", *platform, "--target", job.target, "--file", str(dockerfile),
                                "--build-arg", "NETHERITE_SHA=" + pin, "--iidfile", str(iid), str(source)],
                               job, deadline)
                if code:
                    return code
                image = iid.read_text().strip()
        args = ["create", *platform, "--rm", "--init", "--name", container, "--workdir", job.workdir,
                "--mount", docker_cli.bind_mount(workspace, "/workspace")]
        if not job.image:
            args.extend(_stock_user(environment))
        if job.cpu is not None:
            args.extend(["--cpus", str(job.cpu)])
        if job.memory_mb is not None:
            args.extend(["--memory", f"{job.memory_mb}m"])
        if gpu:
            args.extend(["--gpus", gpu])
        for name in environment:
            args.extend(["--env", name])
        command = job.command
        if not job.image:
            # Enforce the remaining budget even after a hard coordinator exit.
            # Custom images may lack coreutils and retain their original argv.
            seconds = math.ceil(_remaining(job, deadline))
            command = ("timeout", "-k", "5", str(seconds), *command)
        args.extend(["--entrypoint", command[0], "--", image, *command[1:]])
        # Passing a service's HOME or Docker settings by name must preserve the
        # host CLI's engine and registry credentials for this create operation.
        if {"HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG"}.intersection(environment):
            host_config = os.environ.get("DOCKER_CONFIG", str(Path.home() / ".docker"))
            args = ["--config", host_config, "--host", docker_host, *args]
        attempted = True
        code = _invoke(args, job, deadline, environment={**os.environ, **environment}, stdout=subprocess.DEVNULL)
        if code:
            return code
        created = True
        return _invoke(["start", "--attach", container], job, deadline, attached=container)
    except KeyboardInterrupt:
        return 130
    except _Stopped as exc:
        return exc.code
    finally:
        if attempted:
            result = docker_cli.capture("rm", "--force", container)
            if created and result.returncode and "no such container" not in result.stderr.lower():
                raise RuntimeError(f"Cannot remove Docker job {container}: {result.stderr.strip()}")
