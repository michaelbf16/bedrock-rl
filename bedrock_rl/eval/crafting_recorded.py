"""Compatibility imports for the original registered crafting evaluation."""

from bedrock_rl.eval.openai_vision import OpenAIVisionPolicy
from bedrock_rl.eval.recorded_gui import (
    click_value, evaluate, list_questions, prompt_text, read_rows,
    run_recorded as _run_recorded,
)

__all__ = ["click_value", "evaluate", "list_questions", "prompt_text", "read_rows", "run_recorded"]


def run_recorded(args):
    """Score the original crafting shard, or the local shard supplied in args.parquet."""
    from bedrock_rl.benchmarks.gui_crafting import CraftingBenchmark

    def make_policy(model):
        return OpenAIVisionPolicy(model, api=args.api, reasoning_effort=args.reasoning_effort,
                                  timeout=600, retries=2)

    return _run_recorded(args.model, parquet_path=args.parquet or CraftingBenchmark.recorded_parquet(),
                         policy_factory=make_policy)
