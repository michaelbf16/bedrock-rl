import base64
import copy
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from bedrock_rl.eval.openai_vision import OpenAIVisionPolicy, VisionAPIError
from bedrock_rl.eval.responses_vision import build_request, parse_completion


ACTION = {"action": "right_click", "coordinate": [0, 1000]}
CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "computer",
        "arguments": json.dumps(ACTION), "status": "completed"}
LEFT = {"action": "left_click", "coordinate": [100, 200]}
CALL2 = dict(CALL, id="fc_2", call_id="call_2", arguments=json.dumps(LEFT))
MESSAGE = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "phase": "commentary",
           "content": [{"type": "output_text", "annotations": [], "text": "I found the slot."}]}
REASONING = {"type": "reasoning", "id": "rs_1", "summary": [],
             "encrypted_content": "opaque-fixture"}
FRAME = b"\x89PNG\r\n\x1a\n" + b"frame"


def completion(output):
    return {"model": "vision", "id": "resp_1", "status": "completed", "output": output,
            "usage": {"input_tokens": 45, "output_tokens": 15, "total_tokens": 60,
                      "input_tokens_details": {"cached_tokens": 7},
                      "output_tokens_details": {"reasoning_tokens": 6}}}


class ResponsesVisionTests(unittest.TestCase):
    def test_two_http_turns_use_high_reasoning_and_replay_only_the_latest_image(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, self.headers["Authorization"], json.loads(
                    self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.send_header("X-Request-ID", "req_1")
                self.end_headers()
                self.wfile.write(json.dumps(completion([REASONING, CALL, MESSAGE, CALL2])).encode())

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}/v1"
                with patch.dict(os.environ, {"OPENAI_BASE_URL": base, "OPENAI_API_KEY": "test-key"}):
                    policy = OpenAIVisionPolicy("openai/gpt-6.2-astra", reasoning_effort="high")
                    self.addCleanup(policy.close)
                first = policy.predict("Craft it.", FRAME)
                history = policy.complete_turn(first, ["executed", "executed"])
                second = policy.predict("Craft it.", FRAME + b"2", transcript=history)
            finally:
                server.shutdown()
                worker.join()
        self.assertEqual(first["action"], ACTION)
        self.assertEqual(first["actions"], [ACTION, LEFT])
        self.assertEqual(second["actions"], [ACTION, LEFT])
        self.assertEqual((second["request_id"], second["response_id"], second["attempts"]),
                         ("req_1", "resp_1", 1))
        self.assertEqual(first["usage"], {"prompt_tokens": 45, "completion_tokens": 15,
                                          "total_tokens": 60,
                                          "prompt_tokens_details": {"cached_tokens": 7},
                                          "completion_tokens_details": {"reasoning_tokens": 6}})
        for path, auth, wire in requests:
            self.assertEqual((path, auth), ("/v1/responses", "Bearer test-key"))
            self.assertEqual(set(wire), {"model", "input", "store", "include", "reasoning",
                                         "tools", "tool_choice"})
            self.assertEqual(wire["reasoning"], {"effort": "high"})
            self.assertEqual(wire["model"], "openai/gpt-6.2-astra")
            self.assertIs(wire["store"], False)
            self.assertEqual(wire["include"], ["reasoning.encrypted_content"])
            self.assertEqual(wire["tool_choice"], "auto")
            self.assertEqual(len(wire["tools"]), 1)
            self.assertEqual((wire["tools"][0]["type"], wire["tools"][0]["name"]),
                             ("function", "computer"))
            self.assertEqual(json.dumps(wire).count("data:image/png;base64,"), 1)
            self.assertIn("Craft it.", wire["input"][0]["content"][0]["text"])
        history = requests[1][2]["input"]
        self.assertEqual(history[1:5], [REASONING, CALL, MESSAGE, CALL2])
        self.assertEqual(history[5:-1], [{"type": "function_call_output", "call_id": call["call_id"],
                                         "output": "Click accepted."} for call in (CALL, CALL2)])
        self.assertEqual(history[-1]["content"][-1]["image_url"],
                         "data:image/png;base64," + base64.b64encode(FRAME + b"2").decode())

    def test_rejects_malformed_or_missing_calls_and_pairs_all_function_results(self):
        text_action = dict(MESSAGE, content=[{"type": "output_text", "text": json.dumps(ACTION)}])
        for calls in ([], [dict(CALL, name="wrong")],
                      [dict(CALL, arguments="{broken")], [dict(CALL, call_id=None)],
                      [dict(CALL, arguments=json.dumps(dict(ACTION, coordinate=[False, 4])))],
                      [dict(CALL, status="incomplete")], [{"type": "computer_call"}],
                      [{"call_id": "call_1", "name": "computer", "arguments": json.dumps(ACTION)}]):
            with self.subTest(calls=calls):
                original = completion([text_action, *calls])
                saved = copy.deepcopy(original)
                result = parse_completion(original, "r", 1)
                self.assertIsNone(result["action"])
                self.assertEqual(result["actions"], [None] * len(calls))
                items = result["transcript_delta"]
                self.assertIn(text_action, items)
                call_ids = [i["call_id"] for i in items if i.get("type") == "function_call"]
                outputs = [i for i in items if i.get("type") == "function_call_output"]
                self.assertEqual(len(call_ids), len(set(call_ids)))
                self.assertEqual(call_ids, [i["call_id"] for i in outputs])
                self.assertTrue(all("No click executed" in i["output"] for i in outputs))
                self.assertEqual(original, saved)

    def test_finish_without_calls_carries_the_assistant_items(self):
        for items in ([REASONING, MESSAGE], [REASONING], []):
            result = parse_completion(completion(items), "r", 1)
            self.assertEqual(result["actions"], [])
            self.assertEqual(OpenAIVisionPolicy.complete_turn(result, [])[1:], items)

    def test_incomplete_without_any_tool_call_pauses_but_completed_calls_survive(self):
        for reason in ("max_output_tokens", "content_filter"):
            reply = dict(completion([REASONING, MESSAGE]), status="incomplete",
                         incomplete_details={"reason": reason})
            with self.subTest(reason=reason):
                with self.assertRaises(VisionAPIError) as caught:
                    parse_completion(reply, "req", 3)
                self.assertTrue(caught.exception.retryable)
                self.assertEqual((caught.exception.request_id, caught.exception.attempts), ("req", 3))
            reply["output"].append(CALL)
            self.assertEqual(parse_completion(reply, "req", 1)["actions"], [ACTION])

    def test_mixed_calls_preserve_order_pair_ids_and_report_each_outcome(self):
        incomplete = dict(CALL, id="fc_3", call_id="call_3", status="incomplete")
        builtin = {"type": "computer_call", "call_id": "other"}
        reply = completion([REASONING, CALL, incomplete, CALL, builtin, MESSAGE, CALL2])
        original = copy.deepcopy(reply)
        result = parse_completion(reply, "r", 1)
        self.assertEqual(result["actions"], [ACTION, None, None, None, LEFT])
        before = copy.deepcopy(result)
        statuses = ["executed", "invalid", "invalid", "invalid", "skipped_limit"]
        final = OpenAIVisionPolicy.complete_turn(result, statuses)
        self.assertEqual(final[1:4], [REASONING, CALL, incomplete])
        self.assertNotIn("id", final[4])
        self.assertEqual(final[6:8], [MESSAGE, CALL2])
        ids = [v["call_id"] for v in final if v.get("type") == "function_call"]
        self.assertEqual(len(set(ids)), 5)
        self.assertEqual(ids, [v["call_id"] for v in final[-5:]])
        self.assertEqual(final[-5]["output"], "Click accepted.")
        self.assertTrue(all("No click executed" in v["output"] for v in final[-4:-1]))
        self.assertIn("move limit", final[-1]["output"])
        self.assertEqual(result, before)
        self.assertEqual(reply, original)

    def test_filters_historical_images_preserves_text_and_omits_unconfigured_effort(self):
        message = dict(MESSAGE, images=["old-attachment"], content=[
            *MESSAGE["content"], {"type": "output_image", "image_url": "old-frame"}])
        first = parse_completion(completion([message]), None, 1)["transcript_delta"]
        first[0]["content"].append({"type": "input_image", "image_url": "old-user-frame"})
        wire = build_request("vision", "Craft.", FRAME, first)
        self.assertNotIn("reasoning", wire)
        self.assertNotIn("old-", json.dumps(wire))
        self.assertIn("I found the slot.", json.dumps(wire))
        self.assertEqual(json.dumps(wire).count("data:image/png;base64,"), 1)

    def test_transport_failure_raises_instead_of_charging_a_move(self):
        for result in ({}, dict(completion([]), status="failed"),
                       dict(completion([]), error={"code": "server_error"})):
            with self.assertRaises(VisionAPIError) as caught:
                parse_completion(result, "req", 3)
            self.assertTrue(caught.exception.retryable)
            self.assertEqual(caught.exception.attempts, 3)

    def test_partial_envelopes_never_finish_an_episode(self):
        for reply in (
            {"output": []},
            {"output": [MESSAGE]},
            dict(completion([]), status=None),
            completion([{}]),
            completion([{"type": []}]),
            dict(completion([]), incomplete_details="truncated"),
            dict(completion([dict(CALL, status="incomplete")]), status="incomplete"),
        ):
            with self.subTest(reply=reply), self.assertRaises(VisionAPIError) as caught:
                parse_completion(reply, "req-partial", 2)
            self.assertTrue(caught.exception.retryable)
            self.assertEqual((caught.exception.request_id, caught.exception.attempts), ("req-partial", 2))
