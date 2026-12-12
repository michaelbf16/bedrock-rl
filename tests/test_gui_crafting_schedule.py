"""Parallel case admission, progress heartbeats and failure draining."""

from collections import Counter
from contextlib import closing, contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
import unittest
from unittest.mock import Mock, patch

from bedrock_rl.eval.gui import db_open, episode, init_db, schedule_cases
from tests.test_gui_crafting_live import png_frame


class CaseSchedulingTests(unittest.TestCase):
    def test_new_matched_case_starts_while_earlier_case_is_still_running(self):
        released = Event()
        lock = Lock()
        finished = Counter()
        visited = set()
        max_active = 0

        def evaluate(case, model, repetition):
            nonlocal max_active
            with lock:
                visited.add(case)
                max_active = max(max_active, sum(finished[i] != 4 for i in visited))
                if case == 2:
                    self.assertEqual(finished[1], 4)
                    released.set()
            if (case, model, repetition) == (0, "a", 1):
                self.assertTrue(released.wait(3), "scheduler waited for a batch barrier")
            with lock:
                finished[case] += 1
            return "solved"

        status = schedule_cases(range(5), ["a", "b"], 2, 4, evaluate, lambda: None)
        self.assertEqual(status, 0)
        self.assertEqual(finished, {i: 4 for i in range(5)})
        self.assertLessEqual(max_active, 2)

    def test_heartbeat_while_single_request_is_in_flight(self):
        heartbeat = Event()
        publications = []

        def evaluate(case, model, repetition):
            self.assertTrue(heartbeat.wait(3), "no progress report while request was running")
            return "move_limit"

        def publish():
            publications.append(True)
            heartbeat.set()

        status = schedule_cases([0], ["a"], 1, 1, evaluate, publish, report_interval=0.01)
        self.assertEqual(status, 0)
        self.assertGreaterEqual(len(publications), 2)

    def test_failures_stop_new_admissions_and_drain_running_episodes(self):
        second_started = Event()
        finish_second = Event()
        completed = []

        def evaluate(case, model, repetition):
            if case == 0:
                self.assertTrue(second_started.wait(3))
                return "error"
            self.assertEqual(case, 1, "started another episode after a known failure")
            second_started.set()
            self.assertTrue(finish_second.wait(3))
            completed.append(case)
            return "solved"

        status = schedule_cases(range(20), ["a"], 1, 2, evaluate, finish_second.set)
        self.assertEqual(status, 2)
        self.assertEqual(completed, [1])

    def test_interrupt_closes_workers_with_predictions_checkpointed_before_any_step(self):
        cancel, both_predicting = Event(), Event()
        lock = Lock()
        counters = Counter()
        decision = {"action": {"action": "left_click", "coordinate": [60, 70]}, "transcript_delta": []}
        policy = Mock()

        def predict(*args, **kwargs):
            with lock:
                counters["predicted"] += 1
                if counters["predicted"] == 2:
                    both_predicting.set()
            self.assertTrue(cancel.wait(3))
            return decision

        policy.predict.side_effect = predict

        frame = png_frame(0, 0)

        def call(route, payload):
            with lock:
                counters[route] += 1
            state = payload["state"] if route == "step" else payload
            return {"ok": True, "solved": route == "step", "state": state, "frame_b64": frame}

        @contextmanager
        def worker():
            try:
                yield Mock(call=call)
            finally:
                with lock:
                    counters["closed"] += 1

        def interrupt(*args, **kwargs):
            self.assertTrue(both_predicting.wait(3))
            raise KeyboardInterrupt

        cases = [{"trajectory_id": str(i), "case_index": i, "prompt": "click", "max_moves": 5} for i in range(8)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "episodes.sqlite"
            init_db(path, {"version": 3})

            def evaluate(case, model, repetition):
                return episode(path, case, model, repetition, policy, worker, cancelled=cancel.is_set)

            snapshots = []
            with self.assertRaises(KeyboardInterrupt), patch("bedrock_rl.eval.gui.wait", side_effect=interrupt):
                schedule_cases(cases, ["local"], 1, 2, evaluate, lambda: snapshots.append(counters.copy()),
                               cancel_event=cancel)
            self.assertEqual(snapshots[-1], {"start": 2, "closed": 2, "predicted": 2})
            with closing(db_open(path)) as db:
                rows = db.execute("SELECT case_id,status,moves,pending FROM episode ORDER BY case_id").fetchall()
            self.assertEqual([(r["case_id"], r["status"], r["moves"], json.loads(r["pending"])) for r in rows],
                             [("0", "active", 0, decision), ("1", "active", 0, decision)])

            cancel.clear()
            for case in cases[:2]:
                self.assertEqual(evaluate(case, "local", 1), "solved")
            self.assertEqual(counters, {"start": 2, "step": 2, "closed": 4, "predicted": 2})
