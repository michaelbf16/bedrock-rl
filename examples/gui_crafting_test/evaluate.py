"""List GUI crafting questions or score a next-click policy on recorded frames."""

import argparse
import importlib
import json
from pathlib import Path
import sys

# Support running this example straight from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bedrock_rl.eval.recorded_gui import (
    click_value, evaluate, list_questions, open_replay, prompt_text, read_rows,
)

__all__ = ["click_value", "evaluate", "list_questions", "prompt_text", "read_rows"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True, help="Question Parquet for listing or labeled replay Parquet for scoring")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list-questions", action="store_true", help="Write one question per line as JSON")
    mode.add_argument("--policy", metavar="MODULE:FUNCTION", help="Python function accepting prompt and image")
    args = parser.parse_args()
    if args.list_questions:
        import pyarrow.parquet as pq

        with pq.ParquetFile(args.parquet) as parquet:
            list_questions(parquet)
        return
    module, separator, function = args.policy.partition(":")
    if not (separator and module and function):
        parser.error("--policy must have the form MODULE:FUNCTION")
    sys.path.append(str(Path.cwd()))
    with open_replay(args.parquet) as parquet:
        predict = getattr(importlib.import_module(module), function)
        print(json.dumps(evaluate(parquet, predict), indent=2))


if __name__ == "__main__":
    main()
