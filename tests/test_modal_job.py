"""Exercise the finite Modal launcher's workspace boundary without a cloud account."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import shutil
import tarfile
import tempfile
from threading import Event
from unittest.mock import MagicMock
import unittest

from bedrock_rl.config.runtime import ContainerJob
from bedrock_rl.launch.modal_job import _collect, _image, _merge, _snapshot, run_modal_job
from bedrock_rl.launch.uploads import DATA_UPLOAD_IGNORE as FILTERS


class ModalWorkspaceTests(unittest.TestCase):
    def test_relative_files_excluded_paths_and_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source, work = base / "source", base / "work"
            nested = source / "configs"
            nested.mkdir(parents=True)
            (nested / "input").write_bytes(b"initial")
            (source / ".env").write_text("fixture")
            (nested / ".kube").mkdir()
            (nested / ".kube/config").write_text("simulated private data")
            (nested / "symlink").symlink_to(source / ".env")
            (nested / "empty").mkdir()
            (nested / ".env.example").write_text("demo")
            before = _snapshot(source, FILTERS)
            self.assertEqual(set(before), {Path(p) for p in (
                "configs", "configs/input", "configs/empty", "configs/.env.example")})
            shutil.copytree(source, work, symlinks=True)
            (work / "configs/input").write_bytes(b"updated")
            (work / "configs/nested").mkdir()
            (work / "configs/nested/result").write_bytes(b"checkpoint")
            (work / "configs/empty").rmdir()
            (work / ".env").write_text("remote fixture")
            delta = base / "results.tar"
            _collect(source, work, delta, FILTERS)
            with tarfile.open(delta) as archive:
                self.assertEqual(set(archive.getnames()), {"configs/input", "configs/nested",
                                                           "configs/nested/result"})
            _merge(source, delta, before, FILTERS)
            self.assertEqual((nested / "input").read_text(), "updated")
            self.assertEqual((nested / "nested/result").read_text(), "checkpoint")
            self.assertEqual((source / ".env").read_text(), "fixture")
            self.assertTrue((nested / "empty").is_dir())

    def test_two_concurrent_output_merges_preserve_first_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "project"
            source.mkdir()
            (source / "document").write_text("user original")
            before = _snapshot(source, FILTERS)
            def merge(i):
                remote = base / str(i)
                remote.mkdir()
                (remote / "document").write_text(f"edit {i}")
                delta = base / f"{i}.tar"
                _collect(source, remote, delta, FILTERS)
                try:
                    _merge(source, delta, before, FILTERS)
                except ValueError:
                    return "conflict"
                return "saved"
            with ThreadPoolExecutor(2) as pool:
                self.assertCountEqual(pool.map(merge, (1, 2)), ["saved", "conflict"])
            self.assertIn((source / "document").read_text(), {"edit 1", "edit 2"})

    def test_parallel_jobs_share_identical_snapshot_and_keep_both_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "project"
            source.mkdir()
            before = _snapshot(source, FILTERS)
            snapshot = Path(".bedrock/snapshots/task/seed.bsnp")
            for name in ("a", "b"):
                remote = base / name
                (remote / snapshot.parent).mkdir(parents=True)
                (remote / snapshot).write_bytes(b"same snapshot")
                (remote / name).write_text(name)
                _collect(source, remote, base / f"{name}.tar", FILTERS)
            _merge(source, base / "a.tar", before, FILTERS)
            shared = source / snapshot
            inode = shared.stat().st_ino
            _merge(source, base / "b.tar", before, FILTERS)
            self.assertEqual(shared.stat().st_ino, inode)
            self.assertEqual([(source / name).read_text() for name in ("a", "b")], ["a", "b"])
            shared.chmod(shared.stat().st_mode ^ 0o100)
            with self.assertRaisesRegex(ValueError, "Local workspace changed"):
                _merge(source, base / "b.tar", before, FILTERS)

    def test_remote_result_cannot_traverse_or_replace_private_paths_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root, outside = base / "project", base / "outside"
            root.mkdir()
            outside.mkdir()
            (root / "linked").symlink_to(outside, target_is_directory=True)
            before = _snapshot(root, FILTERS)
            for name in ("../escaped", "/tmp/escaped", ".ssh/config", "nested/token.json", "linked/file"):
                with self.subTest(name=name):
                    delta = base / "result.tar"
                    with tarfile.open(delta, "w") as writer:
                        entry = tarfile.TarInfo(name)
                        entry.size = 1
                        writer.addfile(entry, BytesIO(b"x"))
                    with self.assertRaises(ValueError):
                        _merge(root, delta, before, FILTERS)
            self.assertFalse((outside / "file").exists())
            self.assertFalse((base / "escaped").exists())

    def test_selects_stock_cpu_or_gpu_dockerfile_and_registry_override(self):
        source = Path(__file__).resolve().parents[1]
        provider = MagicMock()
        provider.FilePatternMatcher.from_file.return_value = lambda p: False
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            for target in ("cpu", "gpu"):
                job = ContainerJob(("bedrock", "--help"), project, source=source, target=target)
                _image(provider, job, project)
                args, kwargs = provider.Image.from_dockerfile.call_args
                dockerfile = args[0].read_text()
                self.assertEqual("FROM cpu AS default" in dockerfile, target == "cpu")
                self.assertEqual("ARG FINAL_STAGE=gpu" in dockerfile, target == "gpu")
                self.assertEqual(kwargs["context_dir"], source)
                self.assertTrue(kwargs["ignore"](Path("nested/.kube")))
            _image(provider, ContainerJob(("true",), project, image="example:1"), project)
            provider.Image.from_registry.assert_called_once_with("example:1")

    def test_dedicated_project_required_and_cancelled_jobs_do_not_start(self):
        for broad in (Path("/"), Path.home(), Path(tempfile.gettempdir())):
            with self.assertRaisesRegex(ValueError, "dedicated project"):
                _snapshot(broad.resolve(), FILTERS)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "24 hours"):
                run_modal_job(ContainerJob(("true",), Path(tmp), image="fixture", timeout=86401))
            event = Event()
            event.set()
            job = ContainerJob(("bedrock", "--help"), Path(tmp), image="fixture", cancel=event)
            self.assertEqual(run_modal_job(job), 130)
