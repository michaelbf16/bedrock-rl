"""Benchmark definition for GUI crafting in Minecraft 1.11.2."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

DATASET = "afterquery-research/gui-computer-use-crafting"
DATASET_REVISION = "d21f461fc6d42ea488faac4a401188c495b40e1a"
# SHA-256 of eval/native-cases.json serialized with sorted keys and compact separators.
NATIVE_CASES_SHA256 = "40c2fa9c011edd905d1d9549ad0769f62fb4248d8fb9e562f9a82d699708cf6c"


class CraftingBenchmark:
    id = "gui-crafting"
    dataset_revision = DATASET_REVISION
    metric = "native_crafting_success"
    expected_release = "forge-1.11.2-crafting-v1"
    checkpoint_settings = {"native_version": "1.11.2", "move_multiplier": 2,
                           "native_cases_sha256": NATIVE_CASES_SHA256}
    legacy_checkpoint = "bedrock_rl.benchmarks.gui_crafting:CraftingBenchmark"

    @staticmethod
    def validate_start(observation):
        if observation["solved"]:
            raise ValueError("empty-action episode unexpectedly satisfies goal")

    @staticmethod
    def service_spec(bundle):
        from bedrock_rl.adapters.netherite.java_runtime import crafting_service

        path = bundle if bundle is not None else Path(".native-crafting/worker/native-crafting.tgz")
        if not path.is_file():
            raise ValueError(f"Game bundle missing at {path}. Prepare it using "
                             "examples/gui_crafting_test/runtime/README.md or pass --bundle PATH.")
        return crafting_service(path, expected_cases_sha256=NATIVE_CASES_SHA256)

    @staticmethod
    def recorded_parquet():
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=DATASET, filename="replays/test-00000-of-00001.parquet",
                               repo_type="dataset", revision=DATASET_REVISION)

    @staticmethod
    def load_cases(directory, seed):
        if directory is None:
            from huggingface_hub import snapshot_download

            directory = Path(
                snapshot_download(
                    DATASET,
                    repo_type="dataset",
                    revision=DATASET_REVISION,
                    allow_patterns=["questions/test.jsonl", "eval/minimum-moves.jsonl"],
                )
            )

        def read(path):
            return [
                json.loads(line)
                for line in (directory / path).read_text().splitlines()
                if line.strip()
            ]

        questions = read("questions/test.jsonl")
        budgets = read("eval/minimum-moves.jsonl")
        by_id = {q["trajectory_id"]: q for q in questions}
        if not questions or len(by_id) != len(questions) or len(budgets) != len(questions):
            raise ValueError("test question IDs and move budgets must match one-to-one")
        groups = defaultdict(list)
        seen = set()
        for budget in budgets:
            index = budget["case_index"]
            q = by_id.pop(budget["trajectory_id"], None)
            if q is None:
                raise ValueError("test question IDs and move budgets must match one-to-one")
            if (
                type(index) is not int
                or not 0 <= index < len(questions)
                or index in seen
                or q["task_name"] != budget["task_name"]
                or type(budget["minimum_moves"]) is not int
                or budget["minimum_moves"] <= 0
                or budget["max_moves"] != 2 * budget["minimum_moves"]
            ):
                raise ValueError("invalid case index, recipe or move budget")
            seen.add(index)
            # A local budget file can contain annotations. Only the question
            # supplies text sent to the model.
            groups[q["task_name"]].append({**q, **budget, "prompt": q["prompt"]})
        rng = random.Random(seed)
        for group in groups.values():
            rng.shuffle(group)
        ordered = []
        while groups:
            names = sorted(groups)
            rng.shuffle(names)
            for name in names:
                ordered.append(groups[name].pop())
                if not groups[name]:
                    del groups[name]
        return ordered

    @staticmethod
    def verify_runtime(worker, all_cases):
        ids = "\n".join(c["trajectory_id"] for c in sorted(all_cases, key=lambda c: c["case_index"]))
        ids_digest = hashlib.sha256(ids.encode()).hexdigest()
        health = worker.call("health")
        if health.get("ok") is not True:
            raise ValueError("native runtime rejected its health check")
        if health["cases"] != len(all_cases) or health["native_version"] != "1.11.2":
            raise ValueError("runtime version or test split does not match")
        if health.get("official_jar_verified") is not True:
            raise ValueError("native runtime has not verified its client against Mojang's official release")
        if health.get("case_ids_sha256") != ids_digest:
            raise ValueError("runtime inventory IDs and evaluation question IDs differ")
        return health.get("runtime_release")
