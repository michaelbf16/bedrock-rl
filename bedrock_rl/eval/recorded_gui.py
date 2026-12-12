"""Exact next-click agreement on recorded GUI trajectories."""

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from io import BytesIO
import json
from numbers import Integral

from PIL import Image

from bedrock_rl.core.components import object_reference


def prompt_text(prompt):
    match prompt:
        case str():
            return prompt
        case [{"role": "user", "content": str(text)}]:
            return text
    raise ValueError("Expected text or a single user message with text content per trajectory")


def read_rows(parquet, columns):
    for batch in parquet.iter_batches(batch_size=16, columns=columns):
        yield from batch.to_pylist()


@contextmanager
def open_replay(path):
    """Open a labeled GUI replay before constructing a policy or requesting clicks."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        parquet = pq.ParquetFile(path)
    except pa.ArrowInvalid as exc:
        raise ValueError("Recorded scoring requires a labeled replay Parquet with images and actions.") from exc
    with parquet:
        _check_replay_columns(parquet)
        yield parquet


def _check_replay_columns(parquet):
    required = {"trajectory_id", "prompt", "images", "actions"}
    missing = sorted(required.difference(parquet.schema_arrow.names))
    if missing:
        raise ValueError("Recorded scoring requires a labeled replay Parquet. "
                         f"The supplied file is missing {', '.join(missing)}.")


def list_questions(parquet):
    for row in read_rows(parquet, ["trajectory_id", "task_name", "prompt"]):
        row["prompt"] = prompt_text(row["prompt"])
        print(json.dumps(row, ensure_ascii=False))


def click_value(action):
    if not isinstance(action, Mapping):
        return None
    if {key for key, value in action.items() if value is not None} != {"action", "coordinate"}:
        return None
    button = action["action"]
    point = action["coordinate"]
    if button not in ("left_click", "right_click"):
        return None
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        return None
    if not all(isinstance(v, Integral) and not isinstance(v, bool) and 0 <= v <= 1000 for v in point):
        return None
    return button, tuple(point)


def evaluate(parquet, predict):
    _check_replay_columns(parquet)
    total_actions = correct_actions = total_trajectories = exact_trajectories = 0
    for row in read_rows(parquet, ["trajectory_id", "prompt", "images", "actions"]):
        prompt = prompt_text(row["prompt"])
        images, actions = row["images"], row["actions"]
        if not actions or len(images) != len(actions) + 1:
            raise ValueError(f"Invalid frame/action alignment in {row['trajectory_id']}")
        references = [click_value(action) for action in actions]
        for index, reference in enumerate(references):
            if reference is None:
                raise ValueError(f"Invalid reference click in {row['trajectory_id']} at step {index}")
        index = correct_in_trajectory = 0
        while index < len(references):
            with Image.open(BytesIO(images[index]["bytes"])) as frame:
                reply = predict(prompt, frame.convert("RGB"))
            predictions = reply if isinstance(reply, (list, tuple)) else [reply]
            if not predictions:
                break
            for prediction in predictions:
                correct_in_trajectory += click_value(prediction) == references[index]
                index += 1
                if index == len(references):
                    break
        correct_actions += correct_in_trajectory
        total_actions += len(actions)
        exact_trajectories += correct_in_trajectory == len(actions)
        total_trajectories += 1
    if not total_trajectories:
        raise ValueError("The Parquet file contains no trajectories")
    return {
        "correct_actions": correct_actions,
        "total_actions": total_actions,
        "action_accuracy": correct_actions / total_actions,
        "exact_trajectories": exact_trajectories,
        "total_trajectories": total_trajectories,
        "trajectory_accuracy": exact_trajectories / total_trajectories,
    }


def run_recorded(model, *, parquet_path, policy_factory):
    """Score a configured policy on a supplied Parquet shard of GUI trajectories."""
    with ExitStack() as resources:
        trajectories = resources.enter_context(open_replay(parquet_path))
        policy = policy_factory(model)
        if callable(close := getattr(policy, "close", None)):
            resources.callback(close)

        def predict(prompt, image):
            decision = policy.predict(prompt, image)
            return decision["actions"] if "actions" in decision else decision["action"]

        return {"model": model, "api": getattr(policy, "api", None) or object_reference(policy),
                "metric": "recorded_exact_click",
                **evaluate(trajectories, predict)}
