import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from bedrock_rl.config.runtime import HTTPServiceSpec
from bedrock_rl.launch.modal_sandbox import modal_sandbox_service, prepare_modal_service


class ModalSandboxServiceTests(unittest.TestCase):
    def setUp(self):
        self.sdk = MagicMock()
        self.enterContext(patch.dict(sys.modules, modal=self.sdk))
        self.worker = self.sdk.Sandbox.create.return_value
        self.worker.object_id = "test-sandbox"
        credentials = self.worker.create_connect_token.return_value
        credentials.url = "https://example.test/"
        credentials.token = "connect-token"
        self.command = ("python", "-m", "http.server", "8081")

    def test_plain_http_service_with_no_mounts_or_environment(self):
        spec = HTTPServiceSpec(command=self.command, image="python:3.11-slim", port=8081,
                               memory_mb=256, cpu=0.5, timeout=90, startup_timeout=60)
        with modal_sandbox_service(spec) as credentials:
            self.assertEqual(credentials, ("https://example.test", "connect-token"))
            self.worker.terminate.assert_not_called()
        self.assertEqual(self.sdk.Sandbox.create.call_args.args, self.command)
        options = self.sdk.Sandbox.create.call_args.kwargs
        self.assertEqual((options["cpu"], options["memory"], options["timeout"]),
                         ((0.5, 0.5), (256, 256), 90))
        self.assertEqual(options["env"], {})
        self.assertFalse({"secrets", "volumes", "encrypted_ports"} & options.keys())
        self.sdk.Probe.with_tcp.assert_called_once_with(8081, interval_ms=500)
        self.worker.wait_until_ready.assert_called_once_with(timeout=60)
        self.worker.create_connect_token.assert_called_once_with(port=8081, user_metadata=None)
        self.worker.terminate.assert_called_once_with(wait=True)

    def test_opt_in_identity_and_content_cached_private_mount(self):
        local = Path("fixtures.tgz")
        spec = HTTPServiceSpec(command=self.command, packages=("curl",), python_version="3.11",
                               identity_env="HTTP_IDENTITY", mounts=((local, "/srv/input.tgz"),))
        with modal_sandbox_service(spec):
            pass
        image = self.sdk.Image.from_registry.return_value
        image.apt_install.assert_called_once_with("curl")
        image.apt_install.return_value.add_local_file.assert_called_once_with(
            local, "/srv/input.tgz", copy=False)
        env = self.sdk.Sandbox.create.call_args.kwargs["env"]
        self.assertEqual(set(env), {"HTTP_IDENTITY", "HTTP_IDENTITY_HEADER"})
        self.assertEqual(env["HTTP_IDENTITY_HEADER"], "X-Verified-User-Data")
        meta = self.worker.create_connect_token.call_args.kwargs["user_metadata"]
        self.assertEqual(json.loads(meta), env["HTTP_IDENTITY"])

    def test_job_reuses_built_image_for_independent_sandboxes(self):
        open_service = prepare_modal_service(HTTPServiceSpec(command=self.command))
        for _ in range(2):
            with open_service() as (url, headers):
                self.assertEqual(url, "https://example.test")
                self.assertEqual(headers, {"Authorization": "Bearer connect-token"})
        self.sdk.Image.from_registry.return_value.build.assert_called_once()
        self.assertEqual(self.sdk.Sandbox.create.call_count, 2)
        self.assertEqual(self.worker.terminate.call_count, 2)

    def test_terminates_on_startup_failure_and_on_interruption(self):
        spec = HTTPServiceSpec(command=self.command)
        self.worker.wait_until_ready.side_effect = TimeoutError
        with self.assertRaises(TimeoutError), modal_sandbox_service(spec):
            self.fail("unready service was yielded")
        self.worker.terminate.assert_called_once_with(wait=True)
        self.worker.wait_until_ready.side_effect = None
        self.worker.terminate.reset_mock()
        with self.assertRaises(KeyboardInterrupt), modal_sandbox_service(spec):
            raise KeyboardInterrupt
        self.worker.terminate.assert_called_once_with(wait=True)
