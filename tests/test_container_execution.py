"""Every workload uses the public provider contract at the CLI boundary."""

from contextlib import chdir
from importlib.util import find_spec
import os
from pathlib import Path
import tempfile
from threading import Barrier, Lock
import unittest
from unittest.mock import Mock, patch

from bedrock_rl.cli.main import main
from bedrock_rl.launch import ContainerBackend, ContainerJob, get_backend


def custom_backend():
    return ContainerBackend(lambda job: len(job.command), lambda spec: None)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict("os.environ", {"BRL_CONTAINER_IMAGE": "", "BEDROCK_TRACEBACK": "1"}, clear=False))
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        self.backend = Mock()
        self.backend.run.return_value = 0
        self.choose = self.enterContext(patch("bedrock_rl.cli.execution.get_backend", return_value=self.backend))

    def test_default_backend_for_engine_and_model_workloads(self):
        cases = [
            (["trial", "agent.yaml"], "cpu", None),
            (["generate", "data.yaml", "dev"], "cpu", None),
            (["smoke", "task.yaml"], "cpu", None),
            (["task", "render", "task.yaml", "renders"], "cpu", None),
            (["task", "snapshots", "task.yaml"], "cpu", None),
            (["train", "train.yaml"], "gpu", "any"),
            (["eval", "trials", "task.yaml", "--model", "model", "--data", "data.parquet"], "gpu", "any"),
            (["eval", "run", "bench.yaml", "--mode", "recorded", "--model", "model"], "cpu", None),
            (["eval", "summarize", "--point", "base", "0", "records.json", "--summary", "scores.json",
              "--svg", "scores.svg"], "cpu", None),
            (["models", "check", "qwen3-vl"], "gpu", None),
        ]
        for argv, target, gpu in cases:
            with self.subTest(argv=argv):
                self.assertEqual(main([*argv, "--workspace", str(self.workspace)]), 0)
                self.choose.assert_called_with("docker")
                job, = self.backend.run.call_args.args
                self.assertEqual((job.target, job.gpu, job.workspace), (target, gpu, self.workspace))
                self.assertEqual(job.command, ("python", "-m", "bedrock_rl.cli", *argv))
                self.assertEqual(job.environment["BRL_CONTAINER_IMAGE"], "1")

    def test_docker_respects_scheduler_devices_and_training_cluster(self):
        cluster = {"RAY_ADDRESS": "ray-head:6379", "NNODES": "2", "GPUS_PER_NODE": "2"}
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3, 5", **cluster):
            def plan(*argv):
                self.assertEqual(main([*argv, "--workspace", str(self.workspace)]), 0)
                return self.backend.run.call_args.args[0]

            train = ("train", "train.yaml")
            job = plan(*train)
            self.assertEqual((job.gpu, job.env), ("device=3,5", cluster))
            job = plan(*train, "--job-gpu", "device=1", "--env", "NNODES=1")
            self.assertEqual((job.gpu, job.env), ("device=1", {**cluster, "NNODES": "1"}))
            job = plan("eval", "trials", "task.yaml", "--model", "m", "--data", "d.parquet")
            self.assertEqual((job.gpu, job.env), ("device=3,5", {}))
            job = plan(*train, "--image", "custom")
            self.assertEqual((job.gpu, job.env), ("device=3,5", {}))
            job = plan(*train, "--backend", "modal")
            self.assertEqual((job.gpu, job.env), ("any", {}))
            job = plan(*train, "--env", "CUDA_VISIBLE_DEVICES=1")
            self.assertEqual((job.gpu, job.env["CUDA_VISIBLE_DEVICES"]), ("any", "1"))
            os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-abc,MIG-GPU-def/1/2"
            self.assertEqual(plan(*train).gpu, "device=GPU-abc,MIG-GPU-def/1/2")
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                plan(*train)
            self.assertIsNone(plan("smoke", "task.yaml").gpu)

    def test_cloud_arguments_paths_secrets_and_passthrough(self):
        argv = ["eval", "trials", str(self.workspace / "tasks/t.yaml"), "--data", "frozen.parquet",
                "--model", "org/checkpoint", "--env", "LABEL=private value", "--backend", "modal",
                "--forward-env", "PROVIDER_TOKEN", "--job-gpu", "A100", "--image", "project/image",
                "--job-cpus", "2", "--job-timeout", "61", "--workspace", str(self.workspace),
                "--", "--records-out", str(self.workspace / "results.json"), "--image", "nested-option"]
        with patch.dict("os.environ", PROVIDER_TOKEN="fixture value", UNRELATED="do not forward"):
            self.assertEqual(main(argv), 0)
        self.choose.assert_called_once_with("modal")
        job, = self.backend.run.call_args.args
        self.assertEqual((job.gpu, job.image, job.timeout, job.cpu), ("A100", "project/image", 61, 2))
        self.assertEqual(job.env, {"PROVIDER_TOKEN": "fixture value", "LABEL": "private value"})
        self.assertNotIn("private value", repr(job))
        self.assertNotIn("fixture value", repr(job))
        self.assertIn("/workspace/tasks/t.yaml", job.command)
        self.assertEqual(job.command[-5:], ("--", "--records-out", "/workspace/results.json", "--image", "nested-option"))
        self.assertIn("LABEL", job.command)
        self.assertNotIn("--backend", job.command)

    @unittest.skipUnless(find_spec("huggingface_hub"), "requires the data extra")
    def test_recorded_download_uses_host_hub_login_and_honors_opt_out(self):
        argv = ["eval", "run", "bench.yaml", "--mode", "recorded", "--model", "model"]
        token_file = self.workspace / "token"
        token_file.write_text("cached-test-value")
        with patch.dict("os.environ", {"HF_ENDPOINT": "https://hub.example.test"}, clear=True), patch(
            "huggingface_hub.constants.HF_TOKEN_PATH", str(token_file)
        ), patch("huggingface_hub.constants.HF_HUB_DISABLE_IMPLICIT_TOKEN", False):
            self.assertEqual(main(argv), 0)
            job, = self.backend.run.call_args.args
            self.assertEqual(job.env["HF_TOKEN"], "cached-test-value")
            self.assertEqual(job.env["HF_ENDPOINT"], "https://hub.example.test")
            self.assertNotIn("cached-test-value", repr(job))
            for args in (["--parquet", "local.parquet"], ["--backend", "modal"], ["--image", "custom"]):
                with self.subTest(args=args):
                    self.assertEqual(main([*argv, *args]), 0)
                    self.assertNotIn("HF_TOKEN", self.backend.run.call_args.args[0].env)
            with patch("huggingface_hub.constants.HF_HUB_DISABLE_IMPLICIT_TOKEN", True):
                self.assertEqual(main(argv), 0)
                self.assertNotIn("HF_TOKEN", self.backend.run.call_args.args[0].env)
            with patch.dict("os.environ", HF_TOKEN="explicit-test-value"):
                self.assertEqual(main(argv), 0)
                self.assertEqual(self.backend.run.call_args.args[0].env["HF_TOKEN"], "explicit-test-value")

    def test_existing_container_executes_the_command_once(self):
        with patch.dict("os.environ", BRL_CONTAINER_IMAGE="1"), patch(
                "bedrock_rl.cli.main.cmd_smoke", return_value=13) as worker:
            self.assertEqual(main(["smoke"]), 13)
            worker.assert_called_once()
        self.choose.assert_not_called()

    def test_standalone_replay_resolves_sibling_shards_for_stock_docker(self):
        project = self.workspace / "project"
        project.mkdir()
        data = self.workspace / "shards"
        data.mkdir()
        shard = data / "test shard.parquet"
        shard.touch()
        argv = ["eval", "run", "--mode", "recorded", "--model", "model"]
        with chdir(project):
            for path in (str(shard), "../shards/test shard.parquet"):
                for flags in (["--parquet", path], ["--parquet=" + path]):
                    with self.subTest(flags=flags):
                        self.assertEqual(main([*argv, *flags]), 0)
                        job, = self.backend.run.call_args.args
                        self.assertEqual(job.workspace, data)
                        self.assertEqual(job.command[-1].removeprefix("--parquet="),
                                         "/workspace/test shard.parquet")
            for provider in (["--backend", "modal"], ["--backend", "custom:backend"],
                             ["--backend", "docker", "--image", "custom-image"]):
                with self.subTest(provider=provider):
                    with self.assertRaisesRegex(ValueError, "outside the job workspace"):
                        main([*argv, "--parquet=../shards/test shard.parquet", *provider])
                    self.assertEqual(main([*argv, "--parquet", shard.name, *provider,
                                           "--workspace", str(data)]), 0)
                    job, = self.backend.run.call_args.args
                    self.assertEqual(job.workspace, data)
                    self.assertEqual(job.command[-1], "/workspace/test shard.parquet")

    def test_worker_outputs_must_survive_in_the_workspace(self):
        checkout = Path(__file__).resolve().parents[1]
        for destination in (self.workspace.parent / "new-directory" / "result.json",
                            checkout / "README.md", "../other/result.json"):
            with self.subTest(destination=destination), self.assertRaisesRegex(ValueError, "outside the job workspace"):
                main(["trial", "agent.yaml", "--output", str(destination), "--workspace", str(self.workspace)])
        self.choose.assert_not_called()
        new_output = self.workspace / "new-directory" / "result.json"
        self.assertEqual(main(["trial", "agent.yaml", "--output", str(new_output),
                               "--workspace", str(self.workspace)]), 0)
        job, = self.backend.run.call_args.args
        self.assertIn("/workspace/new-directory/result.json", job.command)

    def test_project_can_supply_a_provider(self):
        provider = get_backend(f"{__name__}:custom_backend")
        self.assertEqual(provider.run(ContainerJob(("python", "-V"), self.workspace)), 2)

    def test_batch_plans_each_command_once(self):
        manifest = self.workspace / "jobs.yaml"
        manifest.write_text("- [trial, agent.yaml]\n- [generate, data.yaml, train]\n")
        self.backend.run_many.return_value = [0, 7]
        self.assertEqual(main(["batch", str(manifest), "--n-concurrent", "2", "--backend", "modal"]), 7)
        self.choose.assert_called_once_with("modal")
        jobs, = self.backend.run_many.call_args.args
        self.assertEqual(self.backend.run_many.call_args.kwargs, {"max_concurrent": 2})
        self.assertEqual([j.command[3:] for j in jobs], [("trial", "agent.yaml"), ("generate", "data.yaml", "train")])
        self.assertTrue(all(j.workspace == self.workspace for j in jobs))

    def test_batch_checks_trial_outputs_relative_to_manifest_and_workspace(self):
        project = self.workspace / "project"
        configs = project / "configs"
        configs.mkdir(parents=True)
        (configs / "trial.yaml").write_text("output: ../results/run.json\n")
        manifest = self.workspace / "jobs.yaml"
        argv = ["batch", str(manifest), "--workspace", str(project), "--image", "custom"]
        manifest.write_text(
            "- [trial, configs/trial.yaml]\n"
            "- [trial, image.yaml, --output, /workspace/results/run.json]\n")
        with self.assertRaisesRegex(ValueError, "batch trials 1 and 2 share output"):
            main(argv)
        self.choose.assert_not_called()
        manifest.write_text(
            "- [trial, configs/trial.yaml]\n"
            "- [trial, configs/trial.yaml, --output, results/other.json]\n"
            "- [trial, image.yaml]\n")
        self.backend.run_many.return_value = [0, 0, 0]
        self.assertEqual(main([*argv, "--n-concurrent", "2"]), 0)

    def test_shared_jsonl_output_requires_serial_trials(self):
        manifest = self.workspace / "jobs.yaml"
        manifest.write_text(
            "- [trial, a.yaml, --output, rows.jsonl]\n"
            "- [trial, b.yaml, --output, results/../rows.jsonl]\n")
        with self.assertRaisesRegex(ValueError, "share output"):
            main(["batch", str(manifest), "--n-concurrent", "2"])
        self.choose.assert_not_called()
        self.backend.run_many.return_value = [0, 0]
        self.assertEqual(main(["batch", str(manifest)]), 0)

    def test_backend_batches_use_requested_concurrency(self):
        barrier = Barrier(2, timeout=5)
        lock = Lock()
        active = peak = 0

        def run(job):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            barrier.wait()
            with lock:
                active -= 1
            return int(job.command[0])

        jobs = [ContainerJob((str(i),), self.workspace, image="project/image") for i in range(6)]
        self.assertEqual(ContainerBackend(run, Mock()).run_many(jobs, max_concurrent=2), list(range(6)))
        self.assertEqual((active, peak), (0, 2))
