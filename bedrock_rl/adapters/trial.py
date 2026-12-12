"""Load the same run template for a single trial or a generated dataset."""

from pathlib import Path

import yaml


def load_trial_template(path):
    """Expand a Minecraft task path into ordinary, replaceable run components."""
    path = Path(path).resolve()
    run = yaml.safe_load(path.read_text())
    if not isinstance(run, dict):
        raise TypeError("trial run template must be a mapping")
    reference = run.get("task")
    if not isinstance(reference, str):
        return run
    source = path.parent / reference
    if not source.is_file():
        return run
    document = yaml.safe_load(source.read_text())
    if not isinstance(document, dict) or "goal" not in document or "environment" in document:
        return run

    from bedrock_rl.env.task import Task

    task = Task(document, path=str(source))
    run["task"] = {
        "name": task.name,
        "instruction": task.goal,
        "metadata": {"task_yaml": reference, "task_digest": task.definition()["sha256"]},
        "environment": {
            "type": "bedrock_rl.adapters.netherite.environment:NetheriteEnvironment",
            "task_yaml": reference,
        },
        "verifier": "bedrock_rl.adapters.netherite.reward:EpisodeReward",
    }
    run.setdefault("max_turns", task.max_turns)
    run.setdefault("tools", ["bedrock_rl.adapters.netherite.tools:NetheriteComputerTool"])
    run.setdefault("probes", ["bedrock_rl.adapters.netherite.probes:EpisodeProbe"])
    return run
