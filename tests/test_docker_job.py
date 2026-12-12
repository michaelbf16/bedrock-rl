from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
import subprocess
from subprocess import CompletedProcess, TimeoutExpired
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from bedrock_rl.config.runtime import ContainerJob
from bedrock_rl.launch import docker_job


class DockerJobTests(unittest.TestCase):
    def setUp(self):
        self.scope = self.enterContext(ExitStack())
        self.directory = Path(self.scope.enter_context(TemporaryDirectory()))
        self.job = ContainerJob(("python", "my code.py", "--item=a b"), self.directory, image="custom:test",
                                workdir="/workspace/settings", env={"CUSTOM_TOKEN": "test-only-value"},
                                cpu=.25, memory_mb=128)
        self.check = self.scope.enter_context(patch.object(docker_job.docker_cli, "check_local_engine"))
        self.capture = self.scope.enter_context(patch.object(docker_job.docker_cli, "capture",
                                                             return_value=CompletedProcess([], 0, "", "")))
        self.calls = []

    def invoke(self, args, job, deadline, **options):
        self.calls.append((args, options))
        if args[0] == "build":
            Path(args[args.index("--iidfile") + 1]).write_text("sha256:fresh")
        return 19 if args[0] == "start" else 0

    def test_custom_job_retains_argv_workspace_and_exit_and_forwards_only_named_env(self):
        with patch.object(docker_job, "_invoke", self.invoke):
            result = docker_job.run_docker_job(self.job)
        self.assertEqual(result, 19)
        (args, options), (start, _) = self.calls
        self.assertEqual(args[args.index("--workdir") + 1], "/workspace/settings")
        self.assertEqual(args[args.index("--mount") + 1], f"type=bind,source={self.directory.resolve()},target=/workspace")
        self.assertEqual(args[args.index("--cpus") + 1], "0.25")
        self.assertEqual(args[args.index("--memory") + 1], "128m")
        self.assertEqual(args[-6:], ["--entrypoint", "python", "--", "custom:test", "my code.py", "--item=a b"])
        keys = {args[i+1] for i,a in enumerate(args) if a == "--env"}
        self.assertEqual(keys, {"CUSTOM_TOKEN", "BRL_CONTAINER_IMAGE", "BRL_JOB_WORKSPACE"})
        self.assertNotIn("test-only-value", " ".join(args))
        self.assertEqual(options["environment"]["CUSTOM_TOKEN"], "test-only-value")
        self.assertNotIn("--user", args)
        self.assertNotIn("--gpus", args)
        self.capture.assert_called_once_with("rm", "--force", start[-1])

    def test_job_docker_environment_cannot_redirect_host_container_creation(self):
        self.check.return_value = "unix:///actual.sock"
        job = replace(self.job, env={"DOCKER_HOST": "unix:///inner.sock", "HOME": "/inner"})
        with patch.object(docker_job, "_invoke", self.invoke):
            docker_job.run_docker_job(job)
        args, options = self.calls[0]
        self.assertEqual(args[args.index("--host") + 1], "unix:///actual.sock")
        self.assertIn("--config", args)
        self.assertNotIn("unix:///inner.sock", args)
        self.assertEqual(options["environment"]["DOCKER_HOST"], "unix:///inner.sock")

    def test_stock_target_uses_checkout_pin_immutable_id_and_distinct_gpu_request(self):
        pin = self.directory / "patches/netherite/PINNED_SHA"
        pin.parent.mkdir(parents=True)
        pin.write_text("1" * 40)
        (self.directory / "Dockerfile").touch()
        job = replace(self.job, image=None, target="gpu", source=self.directory)
        with (patch.object(docker_job, "_invoke", self.invoke),
              patch.object(docker_job, "_stock_user", return_value=[]),
              patch.object(docker_job.time, "monotonic", side_effect=[0, 10, 0, 10])):
            docker_job.run_docker_job(job)
            docker_job.run_docker_job(replace(job, gpu="device=1,2"))
        for index in (0,3):
            build = self.calls[index][0]
            self.assertEqual(build[1:5], ["--platform", "linux/amd64", "--target", "gpu"])
            self.assertIn("NETHERITE_SHA=" + "1"*40, build)
            self.assertEqual(build[-1], str(self.directory.resolve()))
            create = self.calls[index+1][0]
            self.assertEqual(create[create.index("--entrypoint"):], [
                "--entrypoint", "timeout", "--", "sha256:fresh", "-k", "5",
                str(job.timeout - 10), *job.command])
        self.assertNotIn("--gpus", self.calls[1][0])
        args = self.calls[4][0]
        self.assertEqual(args[args.index("--gpus")+1], '"device=1,2"')
        self.assertEqual(docker_job._gpu_request("any"), "all")
        with self.assertRaisesRegex(ValueError, "local GPU count"):
            docker_job._gpu_request("H100:2")

    @unittest.skipUnless(os.name == "posix", "requires POSIX signals")
    def test_sigterm_releases_single_and_batch_jobs(self):
        docker = self.directory / "docker"
        docker.write_text("""#!/bin/sh
echo "$1" >> "$EVENTS"
case "$1" in
  start)
    sleep 0.1
    kill -TERM "$PPID"
    for i in 1 2 3 4 5 6 7 8 9 10; do
      test -f "$EVENTS.stopped" && exit 0
      sleep 0.1
    done
    exit 1 ;;
  kill) touch "$EVENTS.stopped" ;;
esac
""")
        docker.chmod(0o700)
        batch = self.directory / "jobs.yaml"
        batch.write_text("- [smoke]\n- [smoke]\n")
        for command in (["smoke"], ["batch", str(batch)]):
            with self.subTest(command=command):
                events = self.directory / f"{command[0]}.log"
                env = {**os.environ, "PATH": f"{self.directory}:{os.environ['PATH']}",
                       "DOCKER_HOST": "unix:///test.sock", "DOCKER_CONTEXT": "",
                       "EVENTS": str(events)}
                result = subprocess.run(
                    [sys.executable, "-m", "bedrock_rl.cli", *command, "--image", "fixture",
                     "--workspace", str(self.directory)], env=env, timeout=10,
                    capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
                self.assertEqual(result.returncode, 130, result.stderr)
                self.assertEqual(events.read_text().splitlines(), ["create", "start", "kill", "rm"])

    def test_rootful_stock_owns_outputs_and_rootless_keeps_its_uid_mapping(self):
        with (patch.object(docker_job.sys, "platform", "linux"), patch.object(docker_job.os, "getuid", return_value=1234),
              patch.object(docker_job.os, "getgid", return_value=123),
              patch.object(docker_job.docker_cli, "checked", return_value='["name=seccomp"]') as security):
            env = {}
            self.assertEqual(docker_job._stock_user(env), ["--user", "1234:123"])
            self.assertEqual(env["HOME"], "/tmp")
            security.return_value = '["name=rootless"]'
            env = {}
            self.assertEqual(docker_job._stock_user(env), [])
            self.assertEqual(env, {})

    def test_installed_wheel_without_source_explains_image_options(self):
        with patch("bedrock_rl.resources.repo_root", return_value=None), self.assertRaisesRegex(ValueError, "--image"):
            docker_job.run_docker_job(replace(self.job, image=None))
        self.capture.assert_not_called()
        self.check.assert_not_called()

    def test_cancelled_before_launch_and_while_a_container_runs(self):
        stop = Event()
        stop.set()
        job = replace(self.job, cancel=stop)
        self.assertEqual(docker_job.run_docker_job(job), 130)
        self.check.assert_not_called()
        stop.clear()
        process = Mock()
        process.poll.return_value = None

        def wait(timeout):
            if not stop.is_set():
                stop.set()
                raise TimeoutExpired("docker", timeout)
            process.poll.return_value = 130
            return 130

        process.wait.side_effect = wait
        with (patch.object(docker_job.shutil, "which", return_value="/bin/docker"),
              patch.object(docker_job.subprocess, "Popen", return_value=process),
              self.assertRaises(docker_job._Stopped) as stopped):
            docker_job._invoke(["start", "--attach", "owned"], job, float("inf"), attached="owned")
        self.assertEqual(stopped.exception.code, 130)
        self.capture.assert_called_once_with("kill", "--signal", "INT", "owned")
