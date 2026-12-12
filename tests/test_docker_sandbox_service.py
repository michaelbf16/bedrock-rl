from contextlib import ExitStack
import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bedrock_rl.config.runtime import HTTPServiceSpec
from bedrock_rl.launch import docker_sandbox as sandbox


class DockerSandboxServiceTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.images = set()
        self.port = "127.0.0.1:37654"
        self.running = "true"
        self.scope = self.enterContext(ExitStack())
        self.scope.enter_context(patch.dict("os.environ", DOCKER_CONTEXT="local", DOCKER_HOST=""))
        self.scope.enter_context(patch.object(sandbox.docker_cli, "capture", side_effect=self.cli))
        self.probe = self.scope.enter_context(patch.object(sandbox, "HTTPConnection")).return_value

    def cli(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if args[0] == "context":
            return CompletedProcess(args, 0, "unix:///var/run/docker.sock", "")
        if args[:2] == ("image", "inspect"):
            return CompletedProcess(args, int(args[2] not in self.images), "", "")
        if args[0] == "build":
            self.images.add(args[args.index("--tag") + 1])
        outputs = {"run": "container-id", "port": self.port, "inspect": self.running}
        return CompletedProcess(args, 0, outputs.get(args[0], ""), "")

    def commands(self, name):
        return [(args, kwargs) for args, kwargs in self.calls if args[0] == name]

    def test_plain_service_publishes_one_ephemeral_loopback_port_and_owns_lifetime(self):
        spec = HTTPServiceSpec(command=("python", "-m", "http.server", "8000"), port=8000,
                               image="python:3.11-slim", cpu=0.5, memory_mb=256, timeout=90)
        with sandbox.docker_sandbox_service(spec) as endpoint:
            self.assertEqual(endpoint, ("http://127.0.0.1:37654", {}))
            self.assertFalse(self.commands("rm"))
        args, kwargs = self.commands("run")[0]
        self.assertEqual(args[args.index("--publish") + 1], "127.0.0.1::8000/tcp")
        self.assertEqual(args[args.index("--cpus") + 1], "0.5")
        self.assertEqual(args[args.index("--memory") + 1], "256m")
        self.assertEqual(args[args.index("--entrypoint") + 1:],
                         ("timeout", spec.image, "-k", "5", "90", *spec.command))
        self.assertIn("--rm", args)
        self.assertIsNone(kwargs["env"])
        self.assertFalse(self.commands("build"))
        self.probe.getresponse.assert_called_once_with()
        name = args[args.index("--name") + 1]
        self.assertEqual(self.commands("rm")[0][0], ("rm", "--force", name))

    def test_images_are_reused_and_private_files_only_mounted_at_runtime(self):
        with TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "local archive.tar"
            bundle.write_bytes(b"private bytes")
            spec = HTTPServiceSpec(command=("bash", "-c", "serve"), packages=("xvfb",), python_version="3.11",
                                   platform="linux/amd64", mounts=((bundle, "/tmp/input.tar"),), identity_env="IDENTITY")
            credentials = []
            for _ in range(2):
                with sandbox.docker_sandbox_service(spec) as (_, headers):
                    credentials.append(json.loads(headers["X-Verified-User-Data"]))
            self.assertNotEqual(*credentials)
            self.assertEqual(len(self.commands("build")), 1)
            build, opts = self.commands("build")[0]
            self.assertEqual(build[build.index("--platform") + 1], spec.platform)
            self.assertEqual(build[-1], "-")
            self.assertNotIn(str(bundle), opts["input"])
            self.assertIn("uv python install --default 3.11", opts["input"])
            self.assertIn("xvfb", opts["input"])
            names = set()
            for (args, kwargs), token in zip(self.commands("run"), credentials):
                self.assertEqual(args[args.index("--mount") + 1],
                                 f"type=bind,source={bundle.resolve()},target=/tmp/input.tar,readonly")
                self.assertEqual(args[args.index("--platform") + 1], spec.platform)
                self.assertNotIn(token, args)
                self.assertEqual(kwargs["env"]["IDENTITY"], token)
                self.assertEqual(kwargs["env"]["IDENTITY_HEADER"], "X-Verified-User-Data")
                names.add(args[args.index("--name") + 1])
            self.assertEqual(len(names), 2)

    def test_rejects_public_binding_and_cleans_up_failed_or_interrupted_services(self):
        spec = HTTPServiceSpec(command=("serve",))
        self.port = "0.0.0.0:37654"
        with self.assertRaisesRegex(RuntimeError, "loopback"), sandbox.docker_sandbox_service(spec):
            self.fail("incorrect host binding")
        self.port = "127.0.0.1:37655"
        self.running = "false"
        with self.assertRaisesRegex(RuntimeError, "exited"), sandbox.docker_sandbox_service(spec):
            self.fail("exited worker")
        self.running = "true"
        with self.assertRaises(KeyboardInterrupt), sandbox.docker_sandbox_service(spec):
            raise KeyboardInterrupt
        self.assertEqual(len(self.commands("rm")), 3)

    def test_rejects_nonlocal_context_before_creating_resources(self):
        with patch.dict("os.environ", DOCKER_CONTEXT="", DOCKER_HOST="ssh://remote.example"):
            with self.assertRaisesRegex(ValueError, "local Docker"), sandbox.docker_sandbox_service(
                HTTPServiceSpec(command=("serve",))
            ):
                self.fail("remote Docker endpoint")
        self.assertFalse(self.calls)
