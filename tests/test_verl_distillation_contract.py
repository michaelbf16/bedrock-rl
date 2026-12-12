"""Contract tests that run only in CI's exact pinned-verl environment."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from bedrock_rl.adapters.verl.distillation import (hydra_overrides,
                                                      load_teachers)


HAS_VERL = importlib.util.find_spec("verl") is not None
HAS_HYDRA = importlib.util.find_spec("hydra") is not None


@unittest.skipUnless(HAS_VERL and HAS_HYDRA,
                     "the exact verl runtime is tested in its CI job")
class VerlDistillationContractTests(unittest.TestCase):
    def test_rl_estimators_and_gspo_loss_exist_at_the_pin(self):
        from verl.trainer.ppo.core_algos import (get_adv_estimator_fn,
                                                 get_policy_loss_fn)

        for estimator in ("grpo", "rloo", "reinforce_plus_plus", "remax"):
            with self.subTest(estimator=estimator):
                self.assertTrue(callable(get_adv_estimator_fn(estimator)))
        self.assertTrue(callable(get_policy_loss_fn("gspo")))

    def test_outcome_reaches_actions_across_tool_results(self):
        import torch
        from verl.experimental.agent_loop.agent_loop import (
            AgentLoopMetrics, AgentLoopOutput)
        from verl.trainer.ppo.core_algos import get_adv_estimator_fn

        from bedrock_rl.adapters.verl.segments import (
            TokenSegment, finalize_segments)

        segments = [TokenSegment("initial", [1]),
                    TokenSegment("assistant", [2, 3]),
                    TokenSegment("tool", [4, 5]),
                    TokenSegment("assistant", [6])]
        for terminal_tool in (False, True):
            tail = [TokenSegment("tool", [7, 8])] if terminal_tool else []
            prompt, response, mask, *_ = finalize_segments(segments + tail, None)
            rows = [AgentLoopOutput(
                prompt_ids=prompt, response_ids=response, response_mask=mask,
                reward_score=score, metrics=AgentLoopMetrics(), extra_fields={},
            ).as_dict() for score in (1.0, -1.0)]
            # Pad after verl places the score on the last attended token.
            def padded(key):
                return torch.nn.functional.pad(
                    torch.stack([row[key] for row in rows]), (0, 2))

            rewards, active = padded("rm_scores"), padded("response_mask")
            expected = torch.tensor([[1.0], [-1.0]]) * active
            for name in ("remax", "reinforce_plus_plus"):
                with self.subTest(estimator=name, terminal_tool=terminal_tool):
                    advantages, returns = get_adv_estimator_fn(name)(
                        token_level_rewards=rewards, response_mask=active,
                        reward_baselines=torch.tensor([0.25, 0.25]),
                        config=SimpleNamespace(gamma=1.0))
                    torch.testing.assert_close(returns, expected)
                    if name == "remax":
                        torch.testing.assert_close(
                            advantages, expected - 0.25 * active)
                    else:
                        torch.testing.assert_close(advantages.sign(), expected)

    def test_reinforce_discount_counts_actions_and_skips_observations(self):
        import torch
        from verl.trainer.ppo.core_algos import get_adv_estimator_fn

        _, returns = get_adv_estimator_fn("reinforce_plus_plus")(
            token_level_rewards=torch.tensor([[0., 0., 0., -0.25, 1., 0.]]),
            response_mask=torch.tensor([[1, 0, 0, 1, 0, 0]]),
            config=SimpleNamespace(gamma=0.5))
        torch.testing.assert_close(
            returns, torch.tensor([[0.375, 0., 0., 0.75, 0., 0.]]))

    def test_pickaxe_launcher_exports_weights_and_keeps_resume_state(self):
        import verl
        from hydra import compose, initialize_config_dir

        from bedrock_rl import models
        from bedrock_rl.config import training
        from bedrock_rl.config.paths import config_relative

        repo = Path(__file__).resolve().parents[1]
        example = repo / "examples" / "equip_pickaxe_grpo"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = training.train_plan(
                training.load(example / "train.yaml"),
                resolve=lambda path: config_relative(path, root))
            # Capture the actual launcher arguments without starting Ray,
            # fetching model weights or requiring a GPU.
            shutil.copy(repo / "bin/rl.sh", root)
            (root / "_common.sh").write_text(r'''
. "$REPO/bin/_common.sh"
brl_require_venv() { :; }
brl_require_flash_attn() { :; }
brl_run() {
    if [ "${4:-}" = --env ]; then
        printf '%s\n' "$MODEL_ENV"
    elif [ "${3:-}" = verl.trainer.main_ppo ]; then
        shift 5  # Skip python -m, module name, config path and name.
        printf '%s\n' "$@" > "$BRL_WORKSPACE/overrides"
    elif [ "$#" = 2 ] && [ "$2" = - ]; then
        "$@"  # serialize the Ray environment
    fi
}
''')
            env = {"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
                   "HOME": directory, "REPO": str(repo),
                   "CUDA_VISIBLE_DEVICES": "0", "BRL_JOB_WORKSPACE": directory,
                   "VERL_HOME": directory, "MODEL_ENV": models.shell_env(plan.model),
                   **plan.env}
            subprocess.run(
                ["bash", str(root / "rl.sh"), str(example / "task.yaml"),
                 plan.model, str(plan.steps)], env=env, check=True)
            overrides = (root / "overrides").read_text().splitlines()
            config_dir = Path(verl.__file__).parent / "trainer" / "config"
            with initialize_config_dir(config_dir=str(config_dir),
                                       version_base=None):
                config = compose(config_name="ppo_trainer", overrides=overrides)
            checkpoint = config.actor_rollout_ref.actor.checkpoint
            state = ["model", "optimizer", "extra"]
            self.assertEqual(checkpoint.save_contents, [*state, "hf_model"])
            self.assertEqual(checkpoint.load_contents, state)
            self.assertEqual(config.trainer.default_local_dir,
                             str(root / "checkpoints"))

    @staticmethod
    def _instantiate(mode, payload, pool):
        import verl
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate

        overrides = hydra_overrides(
            load_teachers(json.dumps(payload), mode), mode,
            teacher_gpus_per_node=pool, teacher_nnodes=1,
            teacher_key="data_source", max_model_len=8192,
            loss_mode="k1", topk=64, use_task_rewards="False",
            use_policy_gradient="True", coefficient=1.0,
            loss_max_clamp="10.0", log_prob_min_clamp="-10.0")
        config_dir = Path(verl.__file__).parent / "trainer" / "config"
        with initialize_config_dir(config_dir=str(config_dir),
                                   version_base=None):
            config = compose(config_name="ppo_trainer", overrides=overrides)
        return instantiate(config.distillation, _convert_="partial")

    def test_single_teacher_opd_matches_the_pinned_verl_schema(self):
        config = self._instantiate("opd", {
            "expert": {
                "model": "Qwen/Qwen3-VL-8B-Instruct",
                "tensor_parallel": 2,
            }
        }, 2)

        self.assertEqual(set(config.teacher_models), {"default"})
        self.assertEqual(config.n_gpus_per_node * config.nnodes, 2)
        self.assertEqual(config.distillation_loss.loss_mode, "k1")
        self.assertTrue(config.distillation_loss.use_policy_gradient)
        self.assertFalse(config.distillation_loss.use_task_rewards)

    def test_routed_mopd_matches_the_pinned_verl_schema(self):
        config = self._instantiate("mopd", {
            "mine": {
                "model": "mining-teacher", "route": "mining",
                "tensor_parallel": 2,
            },
            "craft": {
                "model": "crafting-teacher", "route": "crafting",
                "tensor_parallel": 2,
            },
        }, 4)

        self.assertEqual(set(config.teacher_models), {"mining", "crafting"})
        self.assertEqual(config.n_gpus_per_node * config.nnodes, 4)


if __name__ == "__main__":
    unittest.main()
