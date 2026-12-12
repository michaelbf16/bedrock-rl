import ast
import os
from pathlib import Path
import subprocess
import sys
import unittest

import yaml

from bedrock_rl.core.components import load_object


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "bedrock_rl"


def package_imports(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    return tuple(name for name in imports if name.startswith("bedrock_rl"))


class PackageArchitectureTests(unittest.TestCase):
    def test_package_layer_dependencies(self):
        forbidden = {
            "core": ("adapters", "env", "sdg", "train"),
            "env": ("adapters", "sdg", "train"),
            "adapters": ("cli", "eval", "launch", "sdg", "train"),
            "sdg": ("cli", "eval", "launch", "train"),
            "launch": ("cli",),
        }
        for layer, dependencies in forbidden.items():
            for path in sorted((PACKAGE / layer).rglob("*.py")):
                with self.subTest(path=path.relative_to(ROOT)):
                    imports = {name.split(".")[1] for name in package_imports(path)
                               if name.startswith("bedrock_rl.")}
                    self.assertFalse(imports.intersection(dependencies), imports)

    def test_every_shipped_yaml_component_path_resolves(self):
        references = set()

        def collect(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if (key == "type" and isinstance(child, str)
                            and ":" in child):
                        references.add(child)
                    collect(child)
            elif isinstance(value, list):
                for child in value:
                    collect(child)

        for path in (ROOT / "examples").rglob("*.yaml"):
            collect(yaml.safe_load(path.read_text()))
        failures = []
        for reference in sorted(references):
            try:
                load_object(reference)
            except Exception as exc:
                failures.append(f"{reference}: {exc}")
        self.assertEqual(failures, [])

    def test_root_import_is_lightweight(self):
        command = (
            "import sys; import bedrock_rl; "
            "assert 'torch' not in sys.modules; "
            "assert 'PIL' not in sys.modules; "
            "assert 'bedrock_rl.env.engine' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", command], cwd=ROOT, check=True)

    def test_experts_load_only_when_selected(self):
        command = """
import sys
from bedrock_rl.sdg import GenerationSpec
assert 'bedrock_rl.env.engine' not in sys.modules
from bedrock_rl.sdg import EpisodeDatasetGenerator, ParquetWriter
assert 'bedrock_rl.sdg.policy' not in sys.modules
from bedrock_rl.sdg import SurvivalPolicy
from bedrock_rl.sdg.policy import SurvivalPolicy as same
assert SurvivalPolicy is same
"""
        subprocess.run([sys.executable, "-c", command], cwd=ROOT, check=True)

    def test_bundled_model_registry_keeps_proven_defaults(self):
        from bedrock_rl.models import MODELS

        by_key = {model.key: model for model in MODELS}
        self.assertEqual(len(by_key), len(MODELS))
        self.assertTrue({"qwen2-vl", "qwen3-vl"} <= set(by_key))
        self.assertTrue(all(by_key[key].status == "tested"
                            for key in ("qwen2-vl", "qwen3-vl")))
        self.assertTrue(all(model.image_span for model in MODELS))
        self.assertTrue(all(model.model_types for model in MODELS))

    def test_runtime_doctor_does_not_require_training_stack(self):
        from unittest.mock import patch

        from bedrock_rl.cli import doctor

        runtime = doctor.Check("engine", "ok")
        with (patch.object(doctor, "check_uv", return_value=runtime),
              patch.object(doctor, "repo_check", return_value=runtime),
              patch.object(doctor, "commit_check", return_value=runtime),
              patch.object(doctor, "engine_checks",
                           return_value=[runtime]),
              patch.object(doctor, "verl_home_check") as trainer):
            checks = doctor.run(runtime_only=True)
        self.assertEqual(len(checks), 4)
        trainer.assert_not_called()

    def test_container_doctor_does_not_warn_about_intentionally_absent_git(self):
        from unittest.mock import patch

        from bedrock_rl.cli import doctor

        with (patch.dict(os.environ, {"BRL_CONTAINER_IMAGE": "1"}),
              patch.object(doctor.resources, "repo_root", return_value=ROOT),
              patch.object(doctor, "_run", return_value=None)):
            result = doctor.commit_check()
        self.assertEqual(result.state, "skip")
        self.assertIn("image digest", result.detail)


if __name__ == "__main__":
    unittest.main()
