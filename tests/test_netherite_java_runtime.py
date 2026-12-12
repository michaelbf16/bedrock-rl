import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from bedrock_rl.adapters.netherite.java_runtime import _WORKER_CASE_CHECK, crafting_service


def fixture_bundle(path, cases, *additional_cases):
    with tarfile.open(path, "w:gz") as archive:
        for name in ("classpath.txt", "client.jar", "qrl_client.py", "server.py",
                     "run/options.txt", "run/qrl_launch.json"):
            archive.addfile(tarfile.TarInfo(name))
        for records in (cases, *additional_cases):
            data = json.dumps(records, indent=2).encode()
            info = tarfile.TarInfo("cases.json")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


class NetheriteJavaRuntimeTests(unittest.TestCase):
    def test_prepared_client_bundle_builds_a_service_spec(self):
        digest = hashlib.sha256(b'[{"id":"fixture","wanted":1}]').hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "worker.tgz"
            fixture_bundle(path, [{"wanted": 1, "id": "fixture"}])
            spec = crafting_service(path, timeout=300, idle_timeout=90, expected_cases_sha256=digest)
            self.assertEqual(spec.mounts, ((path.resolve(), "/tmp/native.tgz"),))
            self.assertEqual((spec.cpu, spec.memory_mb, spec.timeout), (2, 4096, 300))
            self.assertEqual(spec.command[4:], (digest, "--idle-timeout", "90"))
            self.assertLess(spec.command[2].index(_WORKER_CASE_CHECK), spec.command[2].index("exec java"))
            # Changing the container lifetime must not impose a shorter inference deadline.
            for lifetime in (120, 7200):
                spec = crafting_service(path, timeout=lifetime)
                self.assertEqual(spec.timeout, lifetime)
                self.assertEqual(spec.command[4:], (digest,))

    def test_worker_checks_extracted_cases_before_launch(self):
        digest = hashlib.sha256(b'[{"id":"fixture","wanted":1}]').hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            for wanted in (1, 2):
                with self.subTest(wanted=wanted):
                    path.write_text(json.dumps([{"wanted": wanted, "id": "fixture"}], indent=2))
                    result = subprocess.run([sys.executable, "-I", "-", digest],
                                            input=_WORKER_CASE_CHECK, cwd=directory, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0 if wanted == 1 else 1, result.stderr)
                    if wanted == 2:
                        self.assertIn("Extracted case definitions differ", result.stderr)

    def test_rejects_changed_inventory_or_goal_with_same_id(self):
        digest = hashlib.sha256(b'[{"id":"fixture","inventory":[1],"wanted":1}]').hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "worker.tgz"
            for inventory, wanted in [([2], 1), ([1], 2)]:
                with self.subTest(inventory=inventory, wanted=wanted):
                    fixture_bundle(path, [{"id": "fixture", "inventory": inventory, "wanted": wanted}])
                    with self.assertRaisesRegex(ValueError, "case definitions"):
                        crafting_service(path, expected_cases_sha256=digest)

    def test_duplicate_cases_member_rejected_without_release_pin(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "worker.tgz"
            fixture_bundle(path, [{"wanted": 1}], [{"wanted": 2}])
            with self.assertRaisesRegex(ValueError, "Duplicate cases.json"):
                crafting_service(path)

    def test_explicit_idle_timeout_requires_integer_seconds_within_lifetime(self):
        for idle in (0, -1, 90.5, True, 301):
            with self.subTest(idle=idle), self.assertRaisesRegex(ValueError, "idle timeout"):
                crafting_service("unused.tgz", timeout=300, idle_timeout=idle)

    def test_archive_excludes_unrelated_files_links_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "worker.tgz"
            for name, kind in (("run/launcher_accounts.json", tarfile.REGTYPE),
                               ("minecraft/assets/tokens.json", tarfile.REGTYPE),
                               ("lib/00-game.jar", tarfile.SYMTYPE),
                               ("../client.jar", tarfile.REGTYPE)):
                with self.subTest(name=name):
                    with tarfile.open(path, "w:gz") as archive:
                        info = tarfile.TarInfo(name)
                        info.type = kind
                        archive.addfile(info)
                    with self.assertRaisesRegex(ValueError, "Unexpected file"):
                        crafting_service(path)
