"""Run an independently configured GUI benchmark through the public CLI."""

import base64
from contextlib import closing, contextmanager, nullcontext, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import yaml


class LightPanelBenchmark:
    metric = "lit button sequences completed"

    def __init__(self, layout):
        self.checkpoint_settings = {"layout": layout}

    @staticmethod
    def service_spec(bundle):
        from bedrock_rl.config.runtime import HTTPServiceSpec
        return HTTPServiceSpec(command=("python", "panel.py"))

    def load_cases(self, directory, seed):
        return json.loads((directory / "panels.json").read_text())

    def verify_runtime(self, worker, all_cases):
        info = worker.call("panel-info")
        if info["panels"] != len(all_cases) or info["layout"] != self.checkpoint_settings["layout"]:
            raise ValueError("light panel layout mismatch")
        return info["release"]


class PixelPolicy:
    api = "local-pixels"

    def __init__(self, model, *, log):
        self.model = model
        self.log = Path(log)

    def predict(self, prompt, image, *, transcript):
        assert prompt == "Press the lit button."
        with Image.open(BytesIO(image)) as frame:
            bright_left = frame.getpixel((0, 0)) > frame.getpixel((1, 0))
        choose_left = bright_left if self.model == "bright" else not bright_left
        action = {"action": "left_click", "coordinate": [250 if choose_left else 750, 500]}
        with self.log.open("a") as stream:
            print(self.model, len(transcript), file=stream)
        return {"action": action, "transcript_delta": [{"clicked": action["coordinate"]}]}



def observation(index, moves, hits):
    image = Image.new("L", (2, 1))
    image.putdata((255, 0) if (index + moves) % 2 == 0 else (0, 255))
    buf = BytesIO()
    image.save(buf, "PNG")
    return {
        "ok": True, "solved": hits == index + 2,
        "state": {"case_index": index, "moves": moves, "hits": hits},
        "frame_b64": base64.b64encode(buf.getvalue()).decode(),
    }


class PanelHandler(BaseHTTPRequestHandler):
    def respond(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/panel-info":
            self.respond({"layout": "pair", "panels": 2, "release": self.server.release})
        else:
            self.send_error(404)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append(self.path)
        if self.path == "/start":
            self.respond(observation(request["case_index"], 0, 0))
            return
        if self.path != "/step":
            self.send_error(404)
            return
        state = request["state"]
        index, moves = state["case_index"], state["moves"]
        if moves == 1 and self.server.interrupt:
            self.server.interrupt = False
            self.send_error(409, "fixture interruption")
            return
        bright = 250 if (index + moves) % 2 == 0 else 750
        hit = request["action"]["coordinate"][0] == bright
        self.respond(observation(index, moves + 1, state["hits"] + hit))

    def log_message(self, *args):
        pass


@contextmanager
def panel_server():
    with ThreadingHTTPServer(("127.0.0.1", 0), PanelHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        server.calls, server.interrupt = [], True
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


class GenericGUIBenchmarkTests(unittest.TestCase):
    def test_numeric_ids_are_reported_and_must_be_distinct_in_sqlite(self):
        from bedrock_rl.eval.gui import run

        cases = [{"case_index": 0, "trajectory_id": 42, "prompt": "Click.", "max_moves": 2}]
        benchmark = SimpleNamespace(
            metric="goal", dataset_revision="fixture-v1",
            load_cases=lambda directory, seed: cases, verify_runtime=lambda *_: "release")
        runtime = SimpleNamespace(call=lambda *_: observation(0, 2, 2))
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            opts = SimpleNamespace(workers=1, repetitions=2, limit=None, model=["a", "b"],
                                   mode="live", parquet=None, dataset_dir=None, api=None,
                                   seed=1, output_dir=Path(tmp), reasoning_effort=None)

            def evaluate():
                return run(opts, benchmark=benchmark, open_runtime=lambda: nullcontext(runtime),
                           policy_factory=lambda model: SimpleNamespace(api="fixture"))

            with patch("bedrock_rl.eval.gui.episode", return_value="solved"):
                with self.assertRaisesRegex(RuntimeError, "incomplete GUI evaluation"):
                    evaluate()
            self.assertEqual(evaluate(), 0)
            summary = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(summary["completed_episodes"], 4)
            self.assertEqual(summary["paired_case_ids"], ["42"])
            self.assertEqual(summary["models"]["a"]["paired_solve_rate"], 1.0)
            self.assertEqual(summary["dataset_revision"], "fixture-v1")
            self.assertEqual(summary["dataset_source"], "benchmark")
            cases.append(dict(cases[0], trajectory_id="42"))
            with self.assertRaisesRegex(ValueError, "distinct trajectory IDs"):
                evaluate()

    def test_imported_benchmark_and_policy_resume_from_pending_move(self):
        from bedrock_rl.cli.main import main

        calls, containers = [], []

        @contextmanager
        def service(spec):
            self.assertEqual(spec.command, ("python", "panel.py"))
            with panel_server() as server:
                server.calls, server.interrupt = calls, not containers
                # On the first resume a misconfigured worker offers a different release.
                server.release = "wrong-layout" if len(containers) == 1 else "light-panel-v1"
                containers.append(server)
                yield f"http://127.0.0.1:{server.server_port}", {}

        self.enterContext(patch("bedrock_rl.launch.docker_sandbox.docker_sandbox_service", service))
        self.enterContext(patch.dict(os.environ, {"BEDROCK_TRACEBACK": "1", "HF_HUB_OFFLINE": "1",
                                                  "OPENAI_API_KEY": "", "OPENAI_BASE_URL": "http://127.0.0.1:1"}))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            output, log = directory / "run", directory / "predictions.txt"
            refs = "tests.test_gui_benchmark_cli"
            manifest = directory / "panel.yaml"
            manifest.write_text(yaml.safe_dump({
                "benchmark": {"type": refs + ":LightPanelBenchmark", "layout": "pair"},
                "policy": {"type": refs + ":PixelPolicy", "config": {"log": str(log)}},
            }))
            cases = [
                {"trajectory_id": f"panel-{i}", "case_index": i, "prompt": "Press the lit button.", "max_moves": cap}
                for i, cap in enumerate((3, 5))
            ]
            (directory / "panels.json").write_text(json.dumps(cases))
            command = ["eval", "run", str(manifest), "--dataset-dir", str(directory),
                       "--output-dir", str(output), "--model", "bright", "--model", "dim",
                       "--n-concurrent", "1"]

            def run_cli(code):
                with redirect_stdout(StringIO()) as log:
                    self.assertEqual(main(command), code, log.getvalue())

            run_cli(2)
            self.assertEqual(log.read_text().splitlines(), ["bright 0", "bright 1"])
            run_cli(2)
            self.assertEqual(log.read_text().splitlines(), ["bright 0", "bright 1"])
            run_cli(0)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["metric"], LightPanelBenchmark.metric)
            self.assertEqual(summary["paired_case_count"], 2)
            self.assertEqual(summary["models"]["bright"]["paired_solve_rate"], 1)
            self.assertEqual(summary["models"]["dim"]["paired_solve_rate"], 0)
            self.assertEqual(summary["model_apis"], {"bright": "local-pixels", "dim": "local-pixels"})
            with closing(sqlite3.connect(output / "episodes.sqlite")) as db:
                rows = db.execute("SELECT model,case_id,cap,moves,status FROM episode ORDER BY model,case_id")
                self.assertEqual(rows.fetchall(), [
                    ("bright", "panel-0", 3, 2, "solved"), ("bright", "panel-1", 5, 3, "solved"),
                    ("dim", "panel-0", 3, 3, "move_limit"), ("dim", "panel-1", 5, 5, "move_limit"),
                ])
            self.assertEqual(len(log.read_text().splitlines()), 13)
            self.assertEqual(calls.count("/start"), 4)
            self.assertEqual(calls.count("/step"), 14)
            self.assertEqual(len(containers), 6)
            snapshots = list(calls), log.read_text()
            run_cli(0)
            self.assertEqual((calls, log.read_text()), snapshots)
            cases[1]["max_moves"] = 7
            (directory / "panels.json").write_text(json.dumps(cases))
            with self.assertRaisesRegex(ValueError, "run settings changed"):
                run_cli(1)
            self.assertEqual(len(containers), 6)
            self.assertEqual((calls, log.read_text()), snapshots)
