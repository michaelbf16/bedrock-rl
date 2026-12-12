import io
import json
import os
from contextlib import redirect_stdout
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from PIL import Image

from bedrock_rl.eval.recorded_gui import list_questions, run_recorded


@unittest.skipUnless(find_spec("pyarrow"), "recorded GUI evaluation requires PyArrow")
class RecordedGUITests(unittest.TestCase):
    def test_crafting_download_selects_only_the_labeled_replay(self):
        from bedrock_rl.benchmarks.gui_crafting import CraftingBenchmark, DATASET, DATASET_REVISION

        hub = Mock()
        with patch.dict("sys.modules", {"huggingface_hub": hub}):
            self.assertIs(CraftingBenchmark.recorded_parquet(), hub.hf_hub_download.return_value)
        hub.hf_hub_download.assert_called_once_with(repo_id=DATASET, repo_type="dataset", revision=DATASET_REVISION,
                                                  filename="replays/test-00000-of-00001.parquet")

    def test_question_manifests_are_rejected_before_opening_policy(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        question = {"trajectory_id": "fixture", "task_name": "button", "prompt": "Click the button."}
        factory = Mock()
        with TemporaryDirectory() as directory:
            parquet = Path(directory) / "test.parquet"
            pq.write_table(pa.Table.from_pylist([question]), parquet)
            stdout = io.StringIO()
            with pq.ParquetFile(parquet) as questions, redirect_stdout(stdout):
                list_questions(questions)
            self.assertEqual(json.loads(stdout.getvalue()), question)
            jsonl = Path(directory) / "test.jsonl"
            jsonl.write_text('{"prompt":"Click the button."}\n')
            for path in (jsonl, parquet):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "labeled replay Parquet"):
                    run_recorded("fixture", parquet_path=path, policy_factory=factory)
        factory.assert_not_called()

    def test_batch_uses_successive_targets_and_observes_only_the_next_frame(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        click = {"action": "left_click", "coordinate": [500, 500]}
        frames = []
        for index in range(4):
            with io.BytesIO() as buffer:
                Image.new("RGB", (1, 1), (index, 0, 0)).save(buffer, format="PNG")
                frames.append({"bytes": buffer.getvalue()})
        row = {"trajectory_id": "three-clicks", "prompt": [{"role": "user", "content": "Press three buttons."}],
               "images": frames, "actions": [click, click, click]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "buttons.parquet"
            pq.write_table(pa.Table.from_pylist([row]), path)
            for last_batch, expected_score in (([click, click], 2), ([], 1)):
                with self.subTest(last_batch=last_batch):
                    seen = []
                    batches = iter(([click, None], last_batch))

                    def predict(prompt, image):
                        seen.append(image.getpixel((0, 0))[0])
                        return {"actions": next(batches)}

                    policy = Mock(api="fixture", predict=predict)
                    result = run_recorded("fixture", parquet_path=path, policy_factory=lambda model: policy)
                    self.assertEqual(seen, [0, 2])
                    self.assertEqual(result["correct_actions"], expected_score)
                    self.assertEqual(result["total_actions"], 3)

    def test_external_file_and_policy_score_recorded_button_and_coordinates(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from bedrock_rl.cli.main import main

        frames = []
        for level in (0, 128, 255):
            with io.BytesIO() as buffer:
                Image.new("L", (2, 1), level).save(buffer, format="PNG")
                frames.append({"bytes": buffer.getvalue()})
        left = {"action": "left_click", "coordinate": [0, 1000]}
        right = dict(left, action="right_click")
        prompt = "Select the file and open its context menu."
        rows = [{"trajectory_id": "desktop-files", "prompt": prompt,
                 "images": frames, "actions": [left, right]}]
        with TemporaryDirectory() as directory:
            shard = Path(directory) / "files.parquet"
            pq.write_table(pa.Table.from_pylist(rows), shard)
            policy = Mock(api="local")
            observations = []

            def predict(task, image):
                observations.append((task, image.mode, image.getpixel((0, 0))))
                return {"action": left}

            policy.predict.side_effect = predict
            output = io.StringIO()
            with (
                patch.dict(os.environ, {"BRL_CONTAINER_IMAGE": "1"}),
                patch("bedrock_rl.eval.openai_vision.OpenAIVisionPolicy", return_value=policy) as factory,
                redirect_stdout(output),
            ):
                code = main(["eval", "run", "--mode", "recorded", "--parquet",
                             str(shard), "--model", "file-policy"])
            self.assertEqual(code, 0)
            result = json.loads(output.getvalue())

            class LocalPolicy:
                def predict(self, prompt, image):
                    return {"action": right}

            local = run_recorded("python", parquet_path=shard, policy_factory=lambda model: LocalPolicy())
        factory.assert_called_once_with(model="file-policy", timeout=600, retries=2)
        policy.close.assert_called_once_with()
        self.assertEqual(local["action_accuracy"], 0.5)
        self.assertEqual(local["api"], f"{LocalPolicy.__module__}:{LocalPolicy.__qualname__}")
        self.assertEqual(observations, [(prompt, "RGB", (0, 0, 0)), (prompt, "RGB", (128, 128, 128))])
        self.assertEqual(result, {"model": "file-policy", "api": "local", "metric": "recorded_exact_click",
                                  "correct_actions": 1, "total_actions": 2, "action_accuracy": 0.5,
                                  "exact_trajectories": 0, "total_trajectories": 1,
                                  "trajectory_accuracy": 0})
