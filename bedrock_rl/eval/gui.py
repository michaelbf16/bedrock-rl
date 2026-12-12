"""Resumable evaluation of policies on stateless GUI runtimes.

A live case provides trajectory_id, case_index, prompt, and max_moves. Its
runtime accepts start(case_index) and step(state, action), returning a PNG
frame, the next explicit state, and a boolean success flag. Policies receive
only the current frame, prompt, and conversation transcript.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, contextmanager
from io import BytesIO
from pathlib import Path

from PIL import Image

from bedrock_rl.core.components import object_reference
from bedrock_rl.launch.runtime import RuntimeUnavailable

from .openai_vision import OpenAIVisionPolicy


TERMINAL_STATUSES = ("solved", "move_limit", "stopped")


def add_arguments(parser):
    parser.add_argument("--mode", choices=("live", "recorded"), default="live")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="vision model ID on the configured endpoint (repeatable)",
    )
    parser.add_argument(
        "--dataset-dir", type=Path, help="local dataset checkout (default downloads eval metadata)"
    )
    parser.add_argument("--parquet", type=Path, help="labeled replay Parquet with images and reference actions")
    parser.add_argument("--output-dir", type=Path, default=Path("gui-results"))
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("-n", "--n-concurrent", "--num-parallel-containers", "--workers",
                        type=int, dest="workers", metavar="N",
                        help="maximum parallel live episodes, one container each (default 1)")
    parser.add_argument("--limit", type=int, help="number of distinct test cases")
    parser.add_argument(
        "--seed", type=int, default=42, help="seed for the shared test-case order"
    )
    parser.add_argument("--api", choices=("chat-completions", "responses"),
                        help="override automatic API selection for every model")
    parser.add_argument("--reasoning-effort", help="optional reasoning_effort setting for the model endpoint")


def db_open(path):
    db = sqlite3.connect(path, timeout=60)
    db.row_factory = sqlite3.Row
    return db


def init_db(path, manifest, *, legacy_settings=False):
    with closing(db_open(path)) as db, db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, manifest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS episode (
              model TEXT, case_id TEXT, repetition INTEGER, cap INTEGER NOT NULL,
              status TEXT NOT NULL DEFAULT 'active', moves INTEGER DEFAULT 0,
              obs TEXT, transcript TEXT NOT NULL DEFAULT '[]',
              pending TEXT, pending_cursor INTEGER NOT NULL DEFAULT 0, error TEXT,
              PRIMARY KEY (model,case_id,repetition));
            CREATE TABLE IF NOT EXISTS decision (
              model TEXT, case_id TEXT, repetition INTEGER, turn INTEGER,
              response TEXT, PRIMARY KEY (model,case_id,repetition,turn));
        """)
        content = json.dumps(manifest, sort_keys=True)
        db.execute("INSERT OR IGNORE INTO config VALUES(1,?)", (content,))
        previous = json.loads(db.execute("SELECT manifest FROM config WHERE id=1").fetchone()[0])
        # A benchmark may discover its release from its first healthy container.
        # A resumed run must continue enforcing the release that was pinned then.
        if "runtime_release" in manifest and manifest["runtime_release"] is None:
            manifest["runtime_release"] = previous.get("runtime_release")
        if previous.get("version") == 2 and manifest.get("version") == 3:
            old_api = {"chat-completions_computer_tool": "chat-completions",
                       "responses_computer_tool": "responses"}.get(previous.get("action_protocol"))
            if old_api:
                previous.update(version=3, action_protocol="computer_tool",
                                model_apis={model: old_api for model in previous["models"]})
        if legacy_settings and "components" not in previous and "components" in manifest:
            previous["components"] = manifest["components"]
        if previous != manifest:
            raise ValueError("run settings changed; choose a fresh --output-dir")
        db.execute("UPDATE config SET manifest=? WHERE id=1", (json.dumps(manifest, sort_keys=True),))
        if "pending_cursor" not in {row["name"] for row in db.execute("PRAGMA table_info(episode)")}:
            db.execute("ALTER TABLE episode ADD COLUMN pending_cursor INTEGER NOT NULL DEFAULT 0")


def check_obs(obs, index):
    if (
        not isinstance(obs, dict)
        or obs.get("ok") is not True
        or type(obs.get("solved")) is not bool
        or not isinstance(obs.get("state"), dict)
        or obs["state"].get("case_index") != index
        or not isinstance(obs.get("frame_b64"), str)
    ):
        raise ValueError("runtime response lacks a frame, matching case index or goal status")
    # Validate before a step consumes its pending click and replaces the
    # previous checkpoint. The next prediction reuses these exact bytes.
    try:
        image = base64.b64decode(obs["frame_b64"], validate=True)
        with Image.open(BytesIO(image), formats=["PNG"]) as frame:
            frame.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("runtime response contains an invalid PNG frame") from exc
    return image


def _case_id(value):
    """Use SQLite's text identity for both scheduling and reporting."""
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError("GUI trajectory IDs must be nonempty strings or integers")
    return str(value)


def episode(db_path, case, model, repetition, policy, open_runtime, *, validate_start=None,
            cancelled=lambda: False):
    key = (model, _case_id(case["trajectory_id"]), repetition)
    where = " WHERE model=? AND case_id=? AND repetition=?"
    cap = case["max_moves"]

    with closing(db_open(db_path)) as db, ExitStack() as environment:
        with db:
            db.execute(
                "INSERT OR IGNORE INTO episode(model,case_id,repetition,cap) VALUES(?,?,?,?)",
                (*key, cap),
            )
        row = db.execute("SELECT * FROM episode" + where, key).fetchone()
        if row["status"] in TERMINAL_STATUSES:
            return row["status"]
        transcript = json.loads(row["transcript"])
        pending = json.loads(row["pending"]) if row["pending"] else None
        cursor = row["pending_cursor"]
        moves = row["moves"]
        try:
            if cancelled():
                return "active"
            if row["obs"] is not None:
                try:
                    obs = json.loads(row["obs"])
                    image = check_obs(obs, case["case_index"])
                except ValueError as exc:
                    raise ValueError("Invalid saved observation. Restore an earlier checkpoint "
                                     "or choose a fresh --output-dir") from exc
            runtime = environment.enter_context(open_runtime())
            if cancelled():
                return "active"
            if row["obs"] is None:
                obs = runtime.call("start", {"case_index": case["case_index"]})
                image = check_obs(obs, case["case_index"])
            if moves == 0 and validate_start is not None:
                validate_start(obs)
            status = "solved" if obs["solved"] else "move_limit" if moves >= cap else "active"
            with db:
                db.execute(
                    "UPDATE episode SET status=?, error=NULL, obs=?" + where,
                    (status, json.dumps(obs) if status == "active" else None, *key),
                )
            if status != "active":
                return status
            turn = db.execute("SELECT COALESCE(MAX(turn),0) FROM decision" + where, key).fetchone()[0]
            while moves < cap:
                if cancelled():
                    return "active"
                if pending is None:
                    # The policy receives one frame. State remains with the runtime.
                    pending = policy.predict(
                        case["prompt"], image, transcript=transcript
                    )
                    with db:
                        db.execute(
                            "UPDATE episode SET pending=?" + where, (json.dumps(pending), *key)
                        )
                    if cancelled():
                        # Resume this model decision without another prediction.
                        return "active"
                actions = pending["actions"] if "actions" in pending else [pending["action"]]
                if actions:
                    action = actions[cursor]
                    if action is not None:
                        obs = runtime.call("step", {"state": obs["state"], "action": action})
                        image = check_obs(obs, case["case_index"])
                    cursor += 1
                    moves += 1
                    status = "solved" if obs["solved"] else "move_limit" if moves == cap else "active"
                else:
                    # A model may finish without taking another action.
                    status = "stopped"
                if status == "active" and cursor < len(actions):
                    # A retry must use the first unconsumed call and its starting state.
                    with db:
                        db.execute("UPDATE episode SET moves=?, obs=?, pending_cursor=?" + where,
                                   (moves, json.dumps(obs), cursor, *key))
                    continue
                delta = pending["transcript_delta"]
                complete_turn = getattr(policy, "complete_turn", None)
                if "actions" in pending and callable(complete_turn):
                    outcomes = ["executed" if action is not None else "invalid" for action in actions[:cursor]]
                    skipped = "skipped_solved" if status == "solved" else "skipped_limit"
                    outcomes.extend([skipped] * (len(actions) - len(outcomes)))
                    delta = complete_turn(pending, outcomes)
                transcript.extend(delta)
                turn += 1
                with db:
                    db.execute(
                        "INSERT INTO decision VALUES(?,?,?,?,?)", (*key, turn, json.dumps(pending))
                    )
                    db.execute(
                        """UPDATE episode SET status=?, moves=?, obs=?, transcript=?,
                               pending=NULL, pending_cursor=0, error=NULL"""
                        + where,
                        (
                            status,
                            moves,
                            json.dumps(obs) if status == "active" else None,
                            json.dumps(transcript),
                            *key,
                        ),
                    )
                pending = None
                cursor = 0
                if status != "active":
                    return status
        except (RuntimeError, ValueError, OSError) as exc:
            with db:
                db.execute(
                    "UPDATE episode SET status='error', error=?" + where, (str(exc)[:300], *key)
                )
            if isinstance(exc, RuntimeUnavailable):
                raise
            print(f"Episode {key} paused: {exc}", flush=True)
            return "error"


def report(db_path, models, repeats, selected, *, metric):
    selected = {_case_id(value) for value in selected}
    with closing(db_open(db_path)) as db:
        rows = list(db.execute("SELECT model,case_id,repetition,status,moves FROM episode"))
    rows = [r for r in rows if r["case_id"] in selected and r["model"] in models
            and 1 <= r["repetition"] <= repeats]
    planned = len(selected) * len(models) * repeats
    done = {
        (r["model"], r["case_id"], r["repetition"]): r["status"]
        for r in rows
        if r["status"] in TERMINAL_STATUSES
    }
    cases = {r["case_id"] for r in rows}
    paired = sorted(
        c for c in cases if all((m, c, i) in done for m in models for i in range(1, repeats + 1))
    )
    scores = {}
    for model in models:
        own = [r for r in rows if r["model"] == model]
        successes = sum(r["status"] == "solved" for r in own)
        completed = sum(r["status"] in TERMINAL_STATUSES for r in own)
        wins = [sum(done[model, c, i] == "solved" for c in paired) for i in range(1, repeats + 1)]
        scores[model] = {
            "solved": successes,
            "stopped": sum(r["status"] == "stopped" for r in own),
            "move_limit": sum(r["status"] == "move_limit" for r in own),
            "completed": completed,
            "errors": sum(r["status"] == "error" for r in own),
            "paired_solved_per_repeat": wins,
            "paired_solve_rate": sum(wins) / (len(paired) * repeats) if paired else None,
        }
    return {
        "metric": metric,
        "planned_episodes": planned,
        "completed_episodes": len(done),
        "paired_case_count": len(paired),
        "paired_case_ids": paired,
        "repetitions": repeats,
        "models": scores,
    }


def schedule_cases(cases, models, repetitions, workers, evaluate, publish, *, report_interval=30,
                   cancel_event=None):
    """Keep a bounded window of matched cases and checkpoint progress while workers drain."""
    unit = len(models) * repetitions
    width = max(1, (2 * workers + unit - 1) // unit)
    ordered = iter(enumerate(cases))
    pending = {}
    remaining = {}
    stopped = threading.Event()
    first_exception = None

    def evaluate_one(case, model, repetition):
        if stopped.is_set():
            return
        try:
            status = evaluate(case, model, repetition)
        except Exception:
            stopped.set()
            raise
        if status == "error":
            stopped.set()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        def fill_window():
            while len(remaining) < width and not stopped.is_set():
                entry = next(ordered, None)
                if entry is None:
                    break
                index, case = entry
                remaining[index] = unit
                for repetition in range(1, repetitions + 1):
                    for model in models:
                        pending[pool.submit(evaluate_one, case, model, repetition)] = index

        try:
            fill_window()
            deadline = time.monotonic() + report_interval
            while pending:
                done, _ = wait(pending, timeout=max(0, deadline - time.monotonic()),
                               return_when=FIRST_COMPLETED)
                case_finished = False
                for future in done:
                    index = pending.pop(future)
                    try:
                        future.result()
                    except Exception as exc:
                        if first_exception is None:
                            first_exception = exc
                    remaining[index] -= 1
                    if remaining[index] == 0:
                        del remaining[index]
                        case_finished = True
                if stopped.is_set():
                    # Already running episodes retain their normal per-turn checkpoints.
                    for future in tuple(pending):
                        if future.cancel():
                            del pending[future]
                else:
                    fill_window()
                if case_finished or not pending or time.monotonic() >= deadline:
                    publish()
                    deadline = time.monotonic() + report_interval
        except KeyboardInterrupt:
            stopped.set()
            if cancel_event is not None:
                cancel_event.set()
            # A running prediction must finish persisting its response before its
            # container is released. Queued episodes must never open a container.
            pool.shutdown(wait=True, cancel_futures=True)
            publish()
            raise
    if first_exception is not None:
        raise first_exception
    return 2 if stopped.is_set() else 0


def run(opts, *, benchmark, open_runtime, policy_factory=OpenAIVisionPolicy,
        component_settings=None, legacy_settings=False):
    """Evaluate cases with the given benchmark, policy factory and runtime opener.

    Supply stable component references and parameters in component_settings when
    using configured factories. Checkpoints may resume only with matching settings.
    """
    def make_policy(model):
        settings = {"timeout": 600, "retries": 2} if policy_factory is OpenAIVisionPolicy else {}
        if opts.api is not None:
            settings["api"] = opts.api
        if opts.reasoning_effort is not None:
            settings["reasoning_effort"] = opts.reasoning_effort
        return policy_factory(model, **settings)

    if (
        min(opts.repetitions, opts.workers) <= 0
        or (opts.limit is not None and opts.limit <= 0)
    ):
        raise ValueError("counts must be positive")
    if not opts.model or len(set(opts.model)) != len(opts.model):
        raise ValueError("provide at least one model and list each model once")
    if opts.mode == "recorded":
        if (
            len(opts.model) != 1
            or opts.repetitions != 1
            or opts.limit is not None
        ):
            raise ValueError("recorded mode scores one model once on all recorded frames")
        from .recorded_gui import run_recorded

        path = opts.parquet if opts.parquet is not None else benchmark.recorded_parquet()
        result = run_recorded(opts.model[0], parquet_path=path, policy_factory=make_policy)
        print(json.dumps(result, indent=2))
        return 0
    if opts.parquet:
        raise ValueError("--parquet applies to recorded mode; live mode reads --dataset-dir")
    all_cases = list(benchmark.load_cases(opts.dataset_dir, opts.seed))
    ids = [_case_id(c["trajectory_id"]) for c in all_cases]
    if not all_cases or len(set(ids)) != len(all_cases):
        raise ValueError("GUI evaluations require nonempty cases with distinct trajectory IDs")
    if any(type(c["max_moves"]) is not int or c["max_moves"] < 0 for c in all_cases):
        raise ValueError("each GUI test case must have a nonnegative move limit")
    cases = all_cases[: opts.limit]
    output = opts.output_dir
    output.mkdir(parents=True, exist_ok=True)
    path = output / "episodes.sqlite"
    manifest = {
        "version": 3,
        "reasoning_effort": opts.reasoning_effort,
        "models": opts.model,
        "seed": opts.seed,
        "repetitions": opts.repetitions,
        "split": hashlib.sha256(json.dumps(all_cases, sort_keys=True).encode()).hexdigest(),
        "images_per_request": 1,
    }
    if component_settings is None:
        component_settings = {"benchmark": object_reference(benchmark),
                              "policy": object_reference(policy_factory)}
    manifest["components"] = component_settings
    # Prevent duplicate model requests when two coordinators point at one run directory.
    import fcntl

    with (output / ".coordinator.lock").open("a") as lock, ExitStack() as clients:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        policies = {}
        for model in opts.model:
            policy = policies[model] = make_policy(model)
            if callable(close := getattr(policy, "close", None)):
                clients.callback(close)
        manifest["model_apis"] = {model: getattr(policy, "api", None) or object_reference(policy)
                                  for model, policy in policies.items()}
        per_model = {model: getattr(policy, "checkpoint_settings", {})
                     for model, policy in policies.items()}
        shared = next(iter(per_model.values()))
        policy_settings = shared if all(value == shared for value in per_model.values()) else {
            "policy_settings": per_model}
        for settings in (getattr(benchmark, "checkpoint_settings", {}), policy_settings):
            if (set(manifest) | {"runtime_release"}).intersection(settings):
                raise ValueError("component checkpoint settings conflict with GUI evaluator settings")
            manifest.update(settings)

        manifest["runtime_release"] = getattr(benchmark, "expected_release", None)
        allow_legacy = legacy_settings and getattr(benchmark, "legacy_checkpoint", None) == object_reference(benchmark)
        init_db(path, manifest, legacy_settings=allow_legacy)
        selected = set(ids[:opts.limit])
        release_lock = threading.Lock()

        @contextmanager
        def verified_runtime():
            with open_runtime() as worker:
                release = benchmark.verify_runtime(worker, all_cases)
                if not isinstance(release, str) or not release:
                    raise ValueError("benchmark.verify_runtime must return a nonempty release ID")
                with release_lock:
                    if manifest["runtime_release"] is None:
                        with closing(db_open(path)) as db, db:
                            pinned = {**manifest, "runtime_release": release}
                            db.execute("UPDATE config SET manifest=? WHERE id=1",
                                       (json.dumps(pinned, sort_keys=True),))
                        manifest["runtime_release"] = release
                    elif manifest["runtime_release"] != release:
                        raise ValueError("container serves a different benchmark release")
                yield worker

        cancel_event = threading.Event()

        def evaluate(case, model, repetition):
            # A lost sandbox can resume the same episode from its saved state and
            # pending click. Close it before provisioning the replacement.
            for attempt in range(2):
                if cancel_event.is_set():
                    return "active"
                try:
                    return episode(path, case, model, repetition, policies[model], verified_runtime,
                                   validate_start=getattr(benchmark, "validate_start", None),
                                   cancelled=cancel_event.is_set)
                except RuntimeUnavailable as exc:
                    if attempt:
                        print(f"Episode {case['trajectory_id']} paused: {exc}", flush=True)
                        return "error"

        complete = False

        def publish():
            nonlocal complete
            results = report(path, opts.model, opts.repetitions, selected, metric=benchmark.metric)
            results["model_apis"] = manifest["model_apis"]
            results["split_sha256"] = manifest["split"]
            results["dataset_source"] = "local" if opts.dataset_dir is not None else "benchmark"
            if opts.dataset_dir is None and getattr(benchmark, "dataset_revision", None):
                results["dataset_revision"] = benchmark.dataset_revision
            complete = results["completed_episodes"] == results["planned_episodes"]
            tmp = output / "summary.tmp"
            tmp.write_text(json.dumps(results, indent=2) + "\n")
            tmp.replace(output / "summary.json")
            print(
                f"{results['completed_episodes']} / {results['planned_episodes']} episodes, "
                f"{results['paired_case_count']} paired cases",
                flush=True,
            )

        status = schedule_cases(cases, opts.model, opts.repetitions, opts.workers, evaluate, publish,
                                cancel_event=cancel_event)
        if status == 0 and not complete:
            raise RuntimeError("incomplete GUI evaluation. Check summary.json and resume the run")
        return status
