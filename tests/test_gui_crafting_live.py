"""Exercise the crafting CLI against model and game fixtures over loopback HTTP."""

import base64
import hashlib
from collections import Counter, defaultdict
from contextlib import closing, contextmanager, nullcontext, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
from importlib.util import find_spec
import json
import os
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image


MODELS = ("first/solver", "second/explorer")
REFERENCE_MARKER = "fixture reference action"
INVENTORY_MARKER = "fixture inventory contents"
PROMPTS = ["Craft a fixture stone block.", "Craft a fixture wooden block."]
MINIMUM = (4, 5)


def png_frame(episode, turn):
    pixels = Image.new("RGB", (854, 480), (episode, turn, 127))
    buffer = BytesIO()
    pixels.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def image_parts(messages):
    return [p["image_url"]["url"] for m in messages if isinstance(m.get("content"), list)
            for p in m["content"] if p.get("type") == "image_url"]


def computer_call(call_id, arguments):
    return {"id": call_id, "type": "function",
            "function": {"name": "computer", "arguments": arguments}}


class Fixture:
    def __init__(self, long_explanations=False):
        self.long_explanations = long_explanations
        self.answers = defaultdict(list)
        self.episodes = {}
        self.frames = {}
        self.requests = []
        self.runtime_auth = []
        self.model_auth = []
        self.attempts = Counter()
        self.actions = defaultdict(list)
        self.lock = Lock()

    def observation(self, episode, turn, solved=False):
        encoded = png_frame(episode, turn)
        self.frames[encoded] = (episode, turn)
        return {"ok": True, "frame_b64": encoded, "solved": solved,
                "hotbar_crafted": int(solved), "reference": REFERENCE_MARKER,
                "future_frame_b64": png_frame(episode, turn + 1),
                "state": {"case_index": self.episodes[episode], "episode": episode,
                          "turn": turn, "slots": {"1": INVENTORY_MARKER}}}

    def read_committed_transcripts(self, db):
        self.committed = {}
        for (encoded,) in db.execute("SELECT transcript FROM episode"):
            transcript = json.loads(encoded)
            first_call = next(call for message in transcript for call in message.get("tool_calls", []))
            episode = int(first_call["id"].split("-")[1])
            self.committed[episode] = transcript

    def handle(self, path, payload, auth):
        with self.lock:
            if path == "/v1/chat/completions":
                self.model_auth.append(auth)
                # Index this reply using the latest frame, and save all payloads for
                # exhaustive request-body assertions after the CLI has completed.
                images = image_parts(payload["messages"])
                episode, turn = self.frames[images[-1].partition(",")[2]]
                model = payload["model"]
                self.attempts[(model, episode)] += 1
                attempt = self.attempts[model, episode]
                self.requests.append((episode, turn, attempt, payload))
                call_id = f"call-{episode}-{attempt}"
                visible = f"Visible step {attempt} in episode {episode}."
                if self.long_explanations:
                    visible += " 槽位🎒e\u0301 λ" * 550 + f" End of visible step {attempt}."
                answer = {"role": "assistant", "content": visible}
                args = json.dumps({"action": "left_click" if model == MODELS[0] else "right_click",
                                   "coordinate": [100, 101]})
                if model == MODELS[1] and attempt == 2 and self.episodes[episode] == 0:
                    # A click-shaped object in visible text has no native tool call.
                    answer["content"] = args
                elif model == MODELS[1] and attempt == 1:
                    answer["tool_calls"] = [computer_call(call_id, "{broken json")]
                elif model == MODELS[1] and attempt == 2:
                    answer["tool_calls"] = [computer_call(call_id, args),
                                            computer_call(call_id+"-bad", "{broken json"),
                                            computer_call(call_id+"-b", args)]
                else:
                    answer["tool_calls"] = [computer_call(call_id, args)]
                self.answers[episode].append(answer)
                return {"id": f"fixture-{len(self.requests)}", "model": model,
                        "choices": [{"finish_reason": "tool_calls" if "tool_calls" in answer else "stop",
                                     "message": answer}],
                        "usage": {"prompt_tokens": 15, "completion_tokens": 10}}
            self.runtime_auth.append(auth)
            if path == "/health":
                ordered_ids = "\n".join(f"fixture-{i}" for i in range(len(PROMPTS)))
                return {"ok": True, "cases": len(PROMPTS), "native_version": "1.11.2",
                        "official_jar_verified": True, "runtime_release": "forge-1.11.2-crafting-v1",
                        "case_ids_sha256": hashlib.sha256(ordered_ids.encode()).hexdigest()}
            if path == "/start":
                episode = len(self.episodes)
                self.episodes[episode] = payload["case_index"]
                return self.observation(episode, 0)
            if path == "/step":
                state = payload["state"]
                episode, turn = state["episode"], state["turn"] + 1
                self.actions[episode].append(payload["action"])
                expected = (4, 10)[state["case_index"]]
                solved = payload["action"]["action"] == "left_click" and turn == expected
                return self.observation(episode, turn, solved)
            raise ValueError(f"unexpected path {path}")


@contextmanager
def endpoints(fixture):
    class Handler(BaseHTTPRequestHandler):
        def handle_request(self):
            n = int(self.headers.get("Content-Length", 0))
            request = json.loads(self.rfile.read(n)) if n else {}
            response = fixture.handle(self.path, request, self.headers.get("Authorization"))
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = handle_request

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with patch("bedrock_rl.benchmarks.gui_crafting.CraftingBenchmark.service_spec"), patch(
                    "bedrock_rl.launch.docker_sandbox.docker_sandbox_service",
                    side_effect=lambda spec: nullcontext((url, {"Authorization": "Bearer runtime-fixture"}))):
                yield url
        finally:
            server.shutdown()
            thread.join()


def write_dataset(root):
    questions = []
    budgets = []
    for i, (prompt, minimum) in enumerate(zip(PROMPTS, MINIMUM)):
        identity = {"trajectory_id": f"fixture-{i}", "task_name": f"fixture{i}_2x2"}
        questions.append({**identity, "prompt": prompt, "reference_action": REFERENCE_MARKER})
        budgets.append({**identity, "case_index": i, "required_count": 1, "item_id": 82,
                        "minimum_moves": minimum, "max_moves": 2 * minimum})
    for name, rows in (("questions/test.jsonl", questions), ("eval/minimum-moves.jsonl", budgets)):
        path = root / name
        path.parent.mkdir()
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class LiveCraftingTest(unittest.TestCase):
    def test_local_move_budgets_cannot_replace_the_question_prompt(self):
        from bedrock_rl.benchmarks.gui_crafting import CraftingBenchmark

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_dataset(root)
            path = root / "eval/minimum-moves.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["prompt"] = "Unrelated annotation"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            cases = CraftingBenchmark.load_cases(root, 42)
            for case in cases:
                self.assertEqual(case["prompt"], PROMPTS[case["case_index"]])

    def test_invalid_frame_preserves_the_last_usable_checkpoint(self):
        from bedrock_rl.eval.gui import episode, init_db

        case = {"case_index": 0, "trajectory_id": "fixture", "prompt": "click", "max_moves": 2}
        frame = png_frame(0, 0)
        start = {"ok": True, "state": {"case_index": 0}, "frame_b64": frame, "solved": False}
        decision = {"actions": [{"action": "right_click", "coordinate": [200, 300]}],
                    "transcript_delta": []}
        policy = SimpleNamespace(predict=Mock(return_value=decision))
        runtime = Mock()
        runtime.call.side_effect = [
            {**start, "frame_b64": "invalid base64"},
            start,
            {**start, "frame_b64": "AA=="},
            {**start, "solved": True},
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.sqlite"
            init_db(path, {})

            def run():
                return episode(path, case, "policy", 1, policy, lambda: nullcontext(runtime))

            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(run(), "error")
                self.assertIsNone(db.execute("SELECT obs FROM episode").fetchone()[0])
                policy.predict.assert_not_called()
                self.assertEqual(run(), "error")
                moves, obs, pending = db.execute("SELECT moves,obs,pending FROM episode").fetchone()
                self.assertEqual((moves, json.loads(obs), json.loads(pending)), (0, start, decision))
                self.assertEqual(run(), "solved")
                self.assertEqual(db.execute("SELECT moves FROM episode").fetchone()[0], 1)
        policy.predict.assert_called_once()
        self.assertEqual([call.args[0] for call in runtime.call.call_args_list],
                         ["start", "start", "step", "step"])
        self.assertEqual(runtime.call.call_args_list[-2], runtime.call.call_args_list[-1])

    def test_invalid_saved_frame_fails_before_provisioning_a_container(self):
        from bedrock_rl.eval.gui import episode, init_db

        case = {"case_index": 0, "trajectory_id": "fixture", "max_moves": 2}
        obs = {"ok": True, "state": {"case_index": 0}, "frame_b64": "AA==", "solved": False}
        worker = Mock()
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp) / "episodes.sqlite"
            init_db(path, {})
            with closing(sqlite3.connect(path)) as db:
                with db:
                    db.execute("INSERT INTO episode(model,case_id,repetition,cap,obs) "
                               "VALUES('model','fixture',1,2,?)", (json.dumps(obs),))
                self.assertEqual(episode(path, case, "model", 1, Mock(), worker), "error")
                self.assertIn("restore an earlier checkpoint",
                              db.execute("SELECT error FROM episode").fetchone()[0].lower())
        worker.assert_not_called()

    def assert_native_request(self, fixture, episode, attempt, payload):
        self.assertNotIn("max_tokens", payload)
        self.assertNotIn("max_completion_tokens", payload)
        tool, = payload["tools"]
        self.assertEqual((tool["type"], tool["function"]["name"]), ("function", "computer"))
        schema = tool["function"]["parameters"]
        self.assertEqual(set(schema["properties"]), {"action", "coordinate"})
        self.assertEqual(set(schema["required"]), {"action", "coordinate"})
        messages = payload["messages"]
        images = image_parts(messages)
        self.assertEqual(len(images), 1)
        case = fixture.episodes[episode]
        previous = fixture.answers[episode][:attempt-1]
        calls = [call for message in previous for call in message.get("tool_calls", [])]
        malformed_ids = {call["id"] for call in calls if call["function"]["arguments"] == "{broken json"}
        turn = len(calls) - len(malformed_ids)
        self.assertEqual(fixture.frames[images[0].partition(",")[2]], (episode, turn))
        self.assertEqual([m for m in messages if m["role"] == "assistant"], previous)
        expected_tool_ids = [call["id"] for m in previous for call in m.get("tool_calls", [])]
        results = [m for m in messages if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in results], expected_tool_ids)
        self.assertTrue(all(isinstance(m["content"], str) and m["content"] for m in results))
        history = [m for m in messages if m["role"] in ("assistant", "tool")]
        self.assertEqual(history, fixture.committed[episode][:len(previous) + len(expected_tool_ids)])
        for result in results:
            rejected = result["tool_call_id"] in malformed_ids
            self.assertIn("Invalid tool call" if rejected else "accepted", result["content"])
        raw = json.dumps(payload)
        self.assertEqual(raw.count("data:image/"), 1)
        self.assertNotIn(png_frame(episode, turn + 1), raw)
        self.assertIn(PROMPTS[case], raw)
        self.assertNotIn(PROMPTS[1-case], raw)
        self.assertNotIn(REFERENCE_MARKER, raw)
        self.assertNotIn(INVENTORY_MARKER, raw)

    def test_mixed_auto_routes_persist_and_close_one_client_per_model(self):
        from bedrock_rl.cli.main import main
        from bedrock_rl.eval.openai_vision import OpenAIVisionPolicy

        class MixedFixture(Fixture):
            def handle(self, path, payload, auth):
                if path != "/v1/responses":
                    return super().handle(path, payload, auth)
                with self.lock:
                    self.model_auth.append(auth)
                    image, = [part["image_url"] for item in payload["input"]
                              if isinstance(item.get("content"), list) for part in item["content"]
                              if part["type"] == "input_image"]
                    episode, turn = self.frames[image.partition(",")[2]]
                    self.requests.append((episode, turn, turn + 1, payload))
                    return {"id": f"response-{episode}-{turn}", "model": payload["model"],
                            "status": "completed", "output": [{"type": "function_call", "name": "computer",
                            "call_id": f"call-{episode}-{turn}", "arguments": json.dumps(
                                {"action":"left_click", "coordinate":[100, 101]})}]}

        created = []

        def track_client(*args, **kwargs):
            client = OpenAIVisionPolicy(*args, **kwargs)
            client.close = Mock(wraps=client.close)
            created.append(client)
            return client

        fixture = MixedFixture()
        routes = {MODELS[0]: "chat-completions", "openai/gpt-5-fixture": "responses"}
        with TemporaryDirectory() as tmp, endpoints(fixture) as url:
            root = Path(tmp)
            write_dataset(root)
            args = ["eval", "gui-crafting", "--dataset-dir", str(root),
                    "--output-dir", str(root / "run"), "--repetitions", "2", "--workers", "3",
                    "--reasoning-effort", "high"]
            for model in routes:
                args.extend(["--model", model])
            env = {"OPENAI_BASE_URL": url + "/v1", "OPENAI_API_KEY": "fixture",
                   "BEDROCK_TRACEBACK": "1"}
            with patch.dict(os.environ, env, clear=True), redirect_stdout(StringIO()), patch(
                    "bedrock_rl.eval.openai_vision.OpenAIVisionPolicy", side_effect=track_client):
                self.assertEqual(main(args), 0)
                self.assertEqual([p.model for p in created], list(routes))
                for p in created:
                    p.close.assert_called_once()
                summary = json.loads((root / "run/summary.json").read_text())
                self.assertEqual(summary["completed_episodes"], 8)
                self.assertEqual(summary["model_apis"], routes)
                with closing(sqlite3.connect(root / "run/episodes.sqlite")) as db:
                    manifest = json.loads(db.execute("SELECT manifest FROM config").fetchone()[0])
                    self.assertEqual((manifest["version"], manifest["model_apis"]), (3, routes))
                    self.assertEqual(summary["split_sha256"], manifest["split"])
                    self.assertEqual(summary["dataset_source"], "local")
                    self.assertNotIn("dataset_revision", summary)
                before = len(fixture.requests)
                with self.assertRaisesRegex(ValueError, "run settings changed"):
                    main([*args, "--api", "chat-completions"])
                self.assertEqual(len(fixture.requests), before)
                for p in created:
                    p.close.assert_called_once()
        for _, _, _, payload in fixture.requests:
            if routes[payload["model"]] == "responses":
                self.assertEqual(payload["reasoning"], {"effort": "high"})
                self.assertIn("input", payload)
            else:
                self.assertEqual(payload["reasoning_effort"], "high")
                self.assertIn("messages", payload)

    def test_resume_upgrades_matching_single_route_manifests(self):
        from bedrock_rl.eval.gui import init_db
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "episodes.sqlite"
            legacy = {"version": 2, "action_protocol": "responses_computer_tool",
                      "models": ["first", "second"], "reasoning_effort": "high"}
            init_db(db, legacy)
            current = {**legacy, "version": 3, "action_protocol": "computer_tool",
                       "model_apis": {"first": "responses", "second": "responses"}}
            with self.assertRaisesRegex(ValueError, "run settings changed"):
                init_db(db, {**current, "action_protocol": "ordered_computer_tools"})
            with self.assertRaisesRegex(ValueError, "run settings changed"):
                init_db(db, {**current, "model_apis": {"first": "responses", "second": "chat-completions"}})
            init_db(db, current)
            with closing(sqlite3.connect(db)) as conn:
                self.assertEqual(json.loads(conn.execute("SELECT manifest FROM config").fetchone()[0]), current)
            components = {"benchmark": {"type": "fixtures:Example", "config": {}},
                          "policy": {"type": "fixtures:Policy", "config": {}}}
            named = {**current, "components": components}
            with self.assertRaisesRegex(ValueError, "run settings changed"):
                init_db(db, named)
            init_db(db, named, legacy_settings=True)
            changed = {**components, "policy": {"type": "fixtures:Policy", "config": {"x": 1}}}
            with self.assertRaisesRegex(ValueError, "run settings changed"):
                init_db(db, {**named, "components": changed}, legacy_settings=True)

    def test_benchmark_can_accept_or_reject_zero_move_success(self):
        from bedrock_rl.benchmarks.gui_crafting import CraftingBenchmark
        from bedrock_rl.eval.gui import episode, init_db

        policy = Mock()
        runtime = Mock()
        case = {"case_index": 0, "trajectory_id": "fixture", "max_moves": 0}
        obs = {"ok": True, "state": {"case_index": 0}, "frame_b64": png_frame(0, 0)}
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "episodes.sqlite"
            init_db(db, {})
            runtime.call.return_value = {**obs, "solved": True}
            self.assertEqual(episode(db, case, "policy", 1, policy, lambda: nullcontext(runtime)), "solved")
            self.assertEqual(episode(db, case, "policy", 2, policy, lambda: nullcontext(runtime),
                                     validate_start=CraftingBenchmark.validate_start), "error")
            runtime.call.return_value = {**obs, "solved": False}
            self.assertEqual(episode(db, case, "policy", 3, policy, lambda: nullcontext(runtime)), "move_limit")
            policy.predict.assert_not_called()

    def test_zero_calls_finish_unsolved_and_legacy_invalid_action_remains_charged(self):
        from bedrock_rl.eval.gui import episode, init_db, report

        case = {"case_index": 0, "trajectory_id": "fixture", "prompt": "click", "max_moves": 2}
        runtime = Mock()
        runtime.call.return_value = {"ok": True, "state": {"case_index": 0},
                                     "solved": False, "frame_b64": png_frame(0, 0)}
        finish = {"actions": [], "transcript_delta": [{"role": "assistant", "content": "Finished."}]}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "episodes.sqlite"
            # Create the legacy schema and a prediction saved before its first step.
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("""CREATE TABLE episode (model TEXT, case_id TEXT, repetition INTEGER, cap INTEGER,
                           status TEXT DEFAULT 'active', moves INTEGER DEFAULT 0, obs TEXT,
                           transcript TEXT DEFAULT '[]', pending TEXT, error TEXT, PRIMARY KEY(model,case_id,repetition))""")
                db.execute("INSERT INTO episode(model,case_id,repetition,cap,pending) VALUES(?,?,?,?,?)",
                           ("legacy", "fixture", 1, 2, json.dumps({"action": None, "transcript_delta": ["invalid"]})))
            init_db(path, {"version": 3})
            for model, expected_moves in (("legacy", 1), ("ordered", 0)):
                policy = SimpleNamespace(predict=Mock(return_value=finish))
                for _ in range(2):
                    self.assertEqual(episode(path, case, model, 1, policy, lambda: nullcontext(runtime)), "stopped")
                policy.predict.assert_called_once()
                with closing(sqlite3.connect(path)) as db:
                    moves, encoded = db.execute("SELECT moves,transcript FROM episode WHERE model=?", (model,)).fetchone()
                    self.assertEqual(moves, expected_moves)
                    expected = (["invalid"] if model == "legacy" else []) + finish["transcript_delta"]
                    self.assertEqual(json.loads(encoded), expected)
            self.assertEqual([call.args[0] for call in runtime.call.call_args_list], ["start", "start"])
            result = report(path, ["legacy", "ordered"], 1, {"fixture"}, metric="goal")
            self.assertEqual((result["completed_episodes"], result["paired_case_count"]), (2, 1))
            self.assertEqual([s["paired_solve_rate"] for s in result["models"].values()], [0.0, 0.0])
            self.assertEqual([s["stopped"] for s in result["models"].values()], [1, 1])

    @unittest.skipUnless(find_spec("pyarrow"), "recorded evaluation requires the data extra")
    def test_legacy_recorded_entrypoint_checks_file_before_opening_client(self):
        from bedrock_rl.eval.crafting_recorded import run_recorded

        with TemporaryDirectory() as tmp, patch("bedrock_rl.eval.crafting_recorded.OpenAIVisionPolicy") as policy:
            args = SimpleNamespace(model="fixture", api=None, reasoning_effort="high",
                                   parquet=Path(tmp) / "missing.parquet")
            with self.assertRaises(FileNotFoundError):
                run_recorded(args)
            policy.assert_not_called()

    def test_full_assistant_and_tool_transcript_survives_checkpoint_resume(self):
        from bedrock_rl.cli.main import main

        class InterruptedRuntime(Fixture):
            failed = False

            def handle(self, path, payload, auth):
                if path == "/step" and payload["state"]["turn"] == 2 and not self.failed:
                    self.failed = True
                    return {"ok": False}
                response = super().handle(path, payload, auth)
                if path == "/v1/chat/completions" and len(self.requests) == 2:
                    calls = response["choices"][0]["message"]["tool_calls"]
                    calls.append(computer_call(calls[0]["id"] + "-b", calls[0]["function"]["arguments"]))
                return response

        fixture = InterruptedRuntime(long_explanations=True)
        with TemporaryDirectory() as temp, endpoints(fixture) as url:
            root = Path(temp)
            write_dataset(root)
            args = ["eval", "gui-crafting", "--model", MODELS[0], "--dataset-dir", str(root),
                    "--output-dir", str(root / "run"), "--limit", "1"]
            env = {"OPENAI_BASE_URL": url + "/v1", "OPENAI_API_KEY": "model-fixture"}
            with patch.dict(os.environ, env, clear=True), redirect_stdout(StringIO()):
                self.assertEqual(main(args), 2)
                self.assertEqual(len(fixture.requests), 2)
                with closing(sqlite3.connect(root / "run/episodes.sqlite")) as db:
                    past, pending, moves, cursor = db.execute(
                        "SELECT transcript,pending,moves,pending_cursor FROM episode").fetchone()
                    self.assertEqual((moves, cursor), (2, 1))
                    for delta, answer in zip([json.loads(past), json.loads(pending)["transcript_delta"]],
                                             fixture.answers[0]):
                        assistant, *feedback = delta
                        self.assertEqual(assistant, answer)
                        self.assertGreater(len(assistant["content"]), 1000)
                        self.assertEqual([result["tool_call_id"] for result in feedback],
                                         [call["id"] for call in answer["tool_calls"]])
                        self.assertTrue(all(r["role"] == "tool" and r["content"] for r in feedback))
                self.assertEqual(main(args), 0)
                summary = json.loads((root / "run/summary.json").read_text())
                self.assertEqual(summary["models"][MODELS[0]]["solved"], 1)
                with closing(sqlite3.connect(root / "run/episodes.sqlite")) as db:
                    fixture.read_committed_transcripts(db)

        self.assertEqual(len(fixture.episodes), 1)
        expected_steps = (4, 10)[fixture.episodes[0]]
        self.assertEqual([turn for _, turn, _, _ in fixture.requests], [0, 1, *range(3, expected_steps)])
        self.assertEqual(len(fixture.actions[0]), expected_steps)
        for episode, turn, attempt, payload in fixture.requests:
            self.assert_native_request(fixture, episode, attempt, payload)

    def test_rollouts_enforce_move_limits_and_current_frame_only(self):
        from bedrock_rl.cli.main import main

        fixture = Fixture()
        with TemporaryDirectory() as temp, endpoints(fixture) as url:
            root = Path(temp)
            write_dataset(root)
            args = ["eval", "gui-crafting", "--model", MODELS[0], "--model", MODELS[1],
                    "--dataset-dir", str(root), "--repetitions", "2",
                    "--output-dir", str(root / "run"), "--workers", "3"]
            env = {"OPENAI_BASE_URL": url + "/v1", "OPENAI_API_KEY": "model-fixture"}
            with patch.dict(os.environ, env, clear=True), redirect_stdout(StringIO()):
                self.assertEqual(main(args), 0)
                initial_count = len(fixture.requests)
                self.assertEqual(main(args), 0)
                self.assertEqual(len(fixture.requests), initial_count, "resume repeated completed work")
            self.assertTrue((root / "run/episodes.sqlite").is_file())
            summary = json.loads((root / "run/summary.json").read_text())
            self.assertEqual(summary["completed_episodes"], 8)
            self.assertEqual(summary["paired_case_count"], 2)
            for model, wins in zip(MODELS, (2, 0)):
                score = summary["models"][model]
                self.assertEqual(score["completed"], 4)
                self.assertEqual(score["errors"], 0)
                self.assertEqual((score["stopped"], score["move_limit"]), (0, 0) if wins else (2, 2))
                self.assertEqual(score["solved"], 2 * wins)
                self.assertEqual(score["paired_solved_per_repeat"], [wins, wins])
                self.assertEqual(score["paired_solve_rate"], wins / 2)
            with closing(sqlite3.connect(root / "run/episodes.sqlite")) as db:
                fixture.read_committed_transcripts(db)
                for model, case, moves, cap, status in db.execute(
                        "SELECT model,case_id,moves,cap,status FROM episode"):
                    index = int(case.split("-")[1])
                    self.assertEqual(cap, 2 * MINIMUM[index])
                    expected = (4, 10)[index] if model == MODELS[0] else (1, cap)[index]
                    self.assertEqual(moves, expected)
                    self.assertEqual(status, "solved" if model == MODELS[0] else ("stopped", "move_limit")[index])
                self.assertEqual(db.execute("SELECT COUNT(*) FROM decision").fetchone()[0],
                                 len(fixture.requests))
        self.assertEqual(set(fixture.model_auth), {"Bearer model-fixture"})
        self.assertEqual(set(fixture.runtime_auth), {"Bearer runtime-fixture"})
        self.assertEqual(len(fixture.episodes), 8)
        per_model_case = Counter()
        for (model, episode), attempts in fixture.attempts.items():
            case = fixture.episodes[episode]
            per_model_case[model, case] += 1
            if model == MODELS[0]:
                self.assertEqual(attempts, (4, 10)[case])
                self.assertEqual(len(fixture.actions[episode]), attempts)
            else:
                self.assertEqual(attempts, (2, 8)[case])
                self.assertEqual(len(fixture.actions[episode]), (0, 8)[case])
        self.assertEqual(per_model_case, Counter({(m, i): 2 for m in MODELS for i in (0, 1)}))
        for episode, turn, attempt, payload in fixture.requests:
            self.assert_native_request(fixture, episode, attempt, payload)

    def test_long_batch_stops_at_first_success_or_primitive_move_limit(self):
        from bedrock_rl.cli.main import main

        class LongBatch(Fixture):
            def handle(self, path, payload, auth):
                response = super().handle(path, payload, auth)
                if path == "/v1/chat/completions":
                    action = "left_click" if payload["model"] == MODELS[0] else "right_click"
                    calls = [computer_call(f"call-{i}", json.dumps({"action": action, "coordinate": [i, 100]}))
                             for i in range(15)]
                    response["choices"][0]["message"]["tool_calls"] = calls
                return response

        fixture = LongBatch()
        with TemporaryDirectory() as temp, endpoints(fixture) as url:
            root = Path(temp)
            write_dataset(root)
            args = ["eval", "gui-crafting", "--model", MODELS[0], "--model", MODELS[1],
                    "--dataset-dir", str(root), "--output-dir", str(root / "run"), "--seed", "0", "--limit", "1"]
            env = {"OPENAI_BASE_URL": url + "/v1", "OPENAI_API_KEY": "model-fixture"}
            with patch.dict(os.environ, env, clear=True), redirect_stdout(StringIO()):
                self.assertEqual(main(args), 0)
                self.assertEqual(main(args), 0)
            self.assertEqual(len(fixture.requests), 2)
            with closing(sqlite3.connect(root / "run/episodes.sqlite")) as db:
                for model, status, moves, encoded in db.execute("SELECT model,status,moves,transcript FROM episode"):
                    episode, = [e for e, _, _, payload in fixture.requests if payload["model"] == model]
                    case = fixture.episodes[episode]
                    solves = model == MODELS[0]
                    expected = (4, 10)[case] if solves else 2 * MINIMUM[case]
                    self.assertEqual((status, moves), ("solved" if solves else "move_limit", expected))
                    self.assertEqual([a["coordinate"][0] for a in fixture.actions[episode]], list(range(moves)))
                    assistant, *feedback = json.loads(encoded)
                    self.assertEqual(assistant, fixture.answers[episode][0])
                    self.assertEqual([r["tool_call_id"] for r in feedback],
                                     [c["id"] for c in assistant["tool_calls"]])
                    self.assertTrue(all("accepted" in r["content"] for r in feedback[:moves]))
                    skipped_reason = "already solved" if solves else "move limit"
                    self.assertTrue(all("skipped" in r["content"] and skipped_reason in r["content"]
                                        for r in feedback[moves:]))


if __name__ == "__main__":
    unittest.main()
