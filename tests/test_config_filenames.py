import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from bedrock_rl.config import training as config
from bedrock_rl.cli.main import task_yaml
from bedrock_rl.resources import task_files
from bedrock_rl.sdg.generation import GenerationSpec


ROOT = Path(__file__).resolve().parents[1]
FARM = ROOT / "examples" / "farm_one_log_sdg"


class ConfigFilenameTests(unittest.TestCase):
    def test_listed_examples_resolve_by_name_and_exclude_generated_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            examples = Path(directory)
            task = examples / "custom" / "task.yml"
            generated = task.parent / "runs" / "seed-1" / "task.yaml"
            generated.parent.mkdir(parents=True)
            task.touch()
            generated.touch()
            with patch("bedrock_rl.resources.task_dirs", return_value=(examples,)):
                self.assertEqual(task_files(), [task_yaml("custom")])
                self.assertEqual(task_yaml("custom"), str(task))
                self.assertEqual(task_yaml(generated), str(generated))

    def test_yaml_roles_do_not_require_conventional_filenames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_path = root / "harvest_a_natural_log.yml"
            data_path = root / "make_my_wood_trajectories.yaml"
            train_path = root / "fine_tune_the_wood_policy.yaml"

            task_path.write_text((FARM / "task.yaml").read_text())

            data = yaml.safe_load((FARM / "data.yaml").read_text())
            data["generator"]["task"] = task_path.name
            data_path.write_text(yaml.safe_dump(data, sort_keys=False))

            spec = GenerationSpec.load(data_path)
            generator = spec.generator.create(
                base_dir=spec.base_dir, metadata=spec.metadata)
            self.assertEqual(generator.task_path, task_path.resolve())

            train_path.write_text(yaml.safe_dump({
                "trainer": "rl",
                "task": task_path.name,
                "model": "qwen3-vl-2b",
                "steps": 1,
                "algorithm": "rloo",
            }, sort_keys=False))
            plan = config.train_plan(
                config.load(train_path),
                resolve=lambda value: str((root / value).resolve()),
                origin=str(train_path),
            )
            self.assertEqual(plan.task, task_path.name)
            self.assertEqual(
                Path(task_yaml(plan.task, base_dir=root)).resolve(),
                task_path.resolve(),
            )


if __name__ == "__main__":
    unittest.main()
