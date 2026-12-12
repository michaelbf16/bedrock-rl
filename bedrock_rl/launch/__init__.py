"""Execution providers for finite jobs and long-running HTTP services."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
import signal
from threading import Event, current_thread, main_thread
from typing import Callable

from bedrock_rl.config.runtime import ContainerJob, HTTPServiceSpec


@contextmanager
def _interrupt_on_termination():
    """Use the existing interrupt cleanup path when a scheduler stops a job."""
    if current_thread() is not main_thread() or signal.getsignal(signal.SIGTERM) != signal.SIG_DFL:
        yield
        return
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


@dataclass(frozen=True)
class ContainerBackend:
    run: Callable[[ContainerJob], int]
    prepare_service: Callable[[HTTPServiceSpec], Callable]

    def run_many(self, jobs, *, max_concurrent=1):
        """Run independent jobs with bounded concurrency; return exit codes in input order."""
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be positive")
        jobs = [job if job.cancel is not None else replace(job, cancel=Event()) for job in jobs]
        with _interrupt_on_termination(), ThreadPoolExecutor(max_workers=max_concurrent) as pool:
            try:
                return list(pool.map(self.run, jobs))
            except BaseException:
                for job in jobs:
                    job.cancel.set()
                pool.shutdown(wait=True, cancel_futures=True)
                raise


def get_backend(name="docker"):
    """Select a built-in provider or a custom backend factory by import path."""
    if name == "docker":
        from .docker_job import run_docker_job
        from .docker_sandbox import docker_sandbox_service
        return ContainerBackend(run_docker_job, lambda spec: partial(docker_sandbox_service, spec))
    if name == "modal":
        from .modal_job import run_modal_job
        from .modal_sandbox import prepare_modal_service
        return ContainerBackend(run_modal_job, prepare_modal_service)
    from bedrock_rl.core.components import ComponentSpec
    return ComponentSpec.parse(name, what="container backend").create()


__all__ = ["ContainerBackend", "ContainerJob", "HTTPServiceSpec", "get_backend"]
