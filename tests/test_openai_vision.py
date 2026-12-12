import base64
import copy
import json
import os
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from bedrock_rl.eval.openai_vision import (
    OpenAIVisionPolicy, VisionAPIError, build_request, parse_completion, resolve_model_api,
)


def response(message, reason="tool_calls"):
    return {"id": "chat-1", "model": "vision", "choices": [
        {"finish_reason": reason, "message": message}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 7}}


def computer(action=None, *, call_id="call1", name="computer"):
    args = {"action": "right_click", "coordinate": [0, 1000]} if action is None else action
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


@contextmanager
def endpoint(replies, **options):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["content-length"])))))
            status, body, headers = replies[len(requests) - 1]
            self.send_response(status)
            self.send_header("content-type", "application/json")
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            env = {"OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
                   "OPENAI_API_KEY": "fixture-token"}
            with patch.dict(os.environ, env):
                policy = OpenAIVisionPolicy("test-vision", **options)
            try:
                yield policy, requests
            finally:
                policy.close()
        finally:
            server.shutdown()
            thread.join()


class OpenAIVisionTests(unittest.TestCase):
    frame = b"\x89PNG\r\n\x1a\n" + b"fixture"
    action = {"action": "right_click", "coordinate": [0, 1000]}

    def test_model_and_endpoint_select_protocol_before_first_request(self):
        response_models = ("gpt-5", "gpt-6.2-astra", "gpt-10-test", "openai/gpt-5-mini",
                           "o1", "o3-pro", "openai/o4-mini")
        chat_models = ("gpt-4o", "openai/gpt-4.1", "claude-opus", "org/gpt-6", "other/o3", "o3rd")
        for model in response_models:
            self.assertEqual(resolve_model_api(model, base_url="https://gateway.test/v1"), "responses")
        for model in chat_models:
            self.assertEqual(resolve_model_api(model, base_url="https://gateway.test/v1"), "chat-completions")
        chat = "https://gateway.test/v1/chat/completions/"
        self.assertEqual(resolve_model_api("gpt-6", base_url=chat), "chat-completions")
        self.assertEqual(resolve_model_api("foo", base_url="https://gateway.test/v1/responses"), "responses")
        self.assertEqual(resolve_model_api("gpt-6", "responses", chat), "responses")

    def test_transport_advertises_one_tool_and_replays_ordered_results(self):
        call = dict(computer(self.action), extra_content={"google": {"thought_signature": "signed-call"}})
        left = {"action": "left_click", "coordinate": [24, 43]}
        message = {"content": None, "tool_calls": [call, computer(left, call_id="call2")],
                   "reasoning_details": [{"data": "opaque"}]}
        replies = [(200, response(message), {"x-request-id": "req-1"}),
                   (200, response({"content": "Done."}, reason="stop"), {})]
        with endpoint(replies) as (policy, requests):
            result = policy.predict("Craft a pickaxe.", self.frame)
            finished = policy.complete_turn(result, ["executed", "executed"])
            done = policy.predict("Craft a pickaxe.", self.frame + b"new", transcript=finished)
            self.assertEqual(done["actions"], [])
            self.assertEqual(policy.complete_turn(done, []), done["transcript_delta"])
        path, wire = requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(set(wire), {"model", "messages", "tools", "tool_choice"})
        self.assertEqual(wire["tool_choice"], "auto")
        self.assertEqual(len(wire["tools"]), 1)
        fn = wire["tools"][0]["function"]
        self.assertEqual(fn["name"], "computer")
        self.assertEqual(fn["parameters"]["required"], ["action", "coordinate"])
        self.assertEqual(fn["parameters"]["properties"]["action"]["enum"],
                         ["left_click", "right_click"])
        self.assertEqual(result["action"], self.action)
        self.assertEqual(result["actions"], [self.action, left])
        assistant, *tools = result["transcript_delta"]
        self.assertEqual(assistant, {"role": "assistant", **message})
        history = requests[1][1]["messages"]
        self.assertEqual(history[1:-1], finished)
        self.assertEqual([t["tool_call_id"] for t in tools], [call["id"], "call2"])
        self.assertTrue(all(t["content"] == "Click requested." for t in tools))
        self.assertEqual([t["content"] for t in history[2:-1]], ["Click accepted."] * 2)
        self.assertEqual(json.dumps(history).count("data:image/png;base64,"), 1)
        self.assertEqual(result["usage"]["prompt_tokens"], 42)
        self.assertEqual((result["request_id"], result["response_id"]), ("req-1", "chat-1"))

    def test_explicit_reasoning_effort_none_uses_uncapped_tools(self):
        replies = [(200, response({"content": None, "tool_calls": [computer()]}), {})]
        with endpoint(replies, reasoning_effort="none") as (policy, requests):
            result = policy.predict("Craft.", self.frame)
        actual = requests[0][1]
        self.assertEqual(actual, build_request("test-vision", "Craft.", self.frame,
                                               reasoning_effort="none"))
        self.assertEqual(actual["reasoning_effort"], "none")
        self.assertEqual(set(actual), {"model", "messages", "tools", "tool_choice", "reasoning_effort"})
        self.assertEqual(result["action"], self.action)
        self.assertNotIn("reasoning_effort", build_request("test-vision", "Craft.", self.frame))

    def test_text_and_malformed_calls_do_not_execute_clicks(self):
        text = json.dumps(self.action)
        malformed = computer()
        malformed["function"]["arguments"] = "{broken"
        bad_type = dict(computer(), type="other")
        bad_id = dict(computer(), id="")
        for calls in ([], [computer(name="schedule")], [bad_type], [bad_id], [malformed],
                      [computer({"action": "middle_click", "coordinate": [0, 0]})],
                      [computer({"actions": [self.action]})],
                      [computer({**self.action, "extra": True})],
                      [computer({**self.action, "coordinate": [True, 0]})],
                      [computer({**self.action, "coordinate": [20.5, 1]})],
                      [computer({**self.action, "coordinate": [1001, 0]})]):
            with self.subTest(calls=calls):
                message = {"role": "assistant", "content": text, "tool_calls": calls}
                out = parse_completion(response(message, "tool_calls" if calls else "stop"), "request", 1)
                self.assertIsNone(out["action"])
                self.assertEqual(out["actions"], [None] * len(calls))
                assistant, *feedback = out["transcript_delta"]
                self.assertEqual(assistant["content"], text)
                self.assertEqual(len(feedback), len(calls))
                self.assertEqual([m["tool_call_id"] for m in feedback],
                                 [c["id"] for c in assistant.get("tool_calls", [])])
                self.assertTrue(all("No click executed" in m["content"] for m in feedback))

    def test_malformed_slot_preserves_other_clicks_and_terminal_feedback(self):
        calls = [computer(call_id="a"), computer(name="wrong", call_id="b"), computer(call_id="c")]
        out = parse_completion(response({"tool_calls": calls}), "r", 1)
        self.assertEqual(out["actions"], [self.action, None, self.action])
        self.assertEqual(out["action"], self.action)
        before = copy.deepcopy(out)
        for skipped, phrase in (("skipped_limit", "move limit"), ("skipped_solved", "already solved")):
            final = OpenAIVisionPolicy.complete_turn(out, ["executed", "invalid", skipped])
            self.assertEqual([t["tool_call_id"] for t in final[1:]], ["a", "b", "c"])
            self.assertEqual(final[1]["content"], "Click accepted.")
            self.assertIn("No click executed", final[2]["content"])
            self.assertIn(phrase, final[3]["content"])
            self.assertEqual(out, before)
        with self.assertRaises(ValueError):
            OpenAIVisionPolicy.complete_turn(out, ["executed"])

    def test_deprecated_or_nonlist_call_is_an_invalid_attempt(self):
        for message in ({"function_call": computer()["function"]}, {"tool_calls": computer()}):
            out = parse_completion(response(message), "r", 1)
            self.assertEqual(out["actions"], [None])
            assistant, feedback = OpenAIVisionPolicy.complete_turn(out, ["invalid"])
            self.assertEqual(assistant["tool_calls"][0]["id"], feedback["tool_call_id"])
            self.assertIn("No click executed", feedback["content"])

    def test_duplicate_and_missing_call_ids_receive_distinct_matching_replies(self):
        cases = [computer(), computer(), {}, None]
        d = parse_completion(response({"content": None, "tool_calls": cases}), "r", 1)
        assistant, *tools = d["transcript_delta"]
        ids = [x["id"] for x in assistant["tool_calls"]]
        self.assertEqual(len(set(ids)), 4)
        self.assertEqual([t["tool_call_id"] for t in tools], ids)
        self.assertEqual(d["actions"], [self.action, None, None, None])
        self.assertEqual(d["action"], self.action)

    def test_interruption_without_a_call_is_resumable_and_stop_is_a_finish(self):
        message = {"content": "Text before finish."}
        for reason in ("length", "content_filter"):
            with self.subTest(reason=reason):
                with self.assertRaises(VisionAPIError) as caught:
                    parse_completion(response(message, reason), "req", 2)
                self.assertTrue(caught.exception.retryable)
                self.assertEqual((caught.exception.request_id, caught.exception.attempts), ("req", 2))
        done = parse_completion(response(message, "stop"), "req", 1)
        self.assertEqual(done["actions"], [])
        self.assertEqual(done["transcript_delta"][0]["content"], message["content"])
        partial = parse_completion(response({"tool_calls": [computer()]}, "length"), "req", 1)
        self.assertEqual(partial["actions"], [self.action])

    def test_partial_envelopes_never_finish_an_episode(self):
        for reply in (
            {"choices": [{"message": {}}]},
            {"choices": [{"message": {"content": "still responding"}}]},
            response({"content": "text"}, None),
            response({}, "stop"),
            response({"role": "assistant", "tool_calls": []}, "tool_calls"),
            response({"content": "text"}, "unknown"),
            response({"tool_calls": [{"type": "function", "id": "truncated",
                                      "function": {"name": "computer", "arguments": "{"}}]}, "length"),
            dict(response({"content": "text"}, "stop"), error={"type": "gateway_error"}),
        ):
            with self.subTest(reply=reply), self.assertRaises(VisionAPIError) as caught:
                parse_completion(reply, "req-partial", 2)
            self.assertTrue(caught.exception.retryable)
            self.assertEqual((caught.exception.request_id, caught.exception.attempts), ("req-partial", 2))
        done = parse_completion(response({"role": "assistant", "content": ""}, "stop"), "req", 1)
        self.assertEqual(done["actions"], [])

    def test_preserves_visible_content_and_opaque_metadata_with_one_current_image(self):
        visible = ("Checking the grid 🪵.\ne\u0301 " * 1700) + " "
        call = dict(computer(), extra_content={"google": {"thought_signature": "opaque-fixture"}})
        returned = {"role": "assistant", "content": [{"type": "text", "text": visible}],
                    "tool_calls": [call], "reasoning_details": [{"type": "opaque", "data": "opaque-fixture"}]}
        original = copy.deepcopy(returned)
        first = parse_completion(response(returned), "req", 1)
        second = parse_completion(response({"role": "assistant", "content": "I need to check."}, "stop"),
                                  "req2", 1)
        transcript = first["transcript_delta"] + second["transcript_delta"]
        before = copy.deepcopy(transcript)
        newest = self.frame + b"latest"
        payload = build_request("vision", "Craft.", newest, transcript)
        messages = payload["messages"]
        self.assertEqual([m["role"] for m in messages],
                         ["user", "assistant", "tool", "user", "assistant", "user"])
        self.assertEqual(messages[1], original)
        self.assertEqual(messages[2]["tool_call_id"], call["id"])
        self.assertEqual(messages[4]["content"], "I need to check.")
        images = [part for m in messages if isinstance(m.get("content"), list)
                  for part in m["content"] if part.get("type") == "image_url"]
        self.assertEqual(len(images), 1)
        self.assertEqual(base64.b64decode(images[0]["image_url"]["url"].split(",", 1)[1]), newest)
        self.assertEqual(transcript, before)
        self.assertEqual(returned, original)
        self.assertNotIn("memory", json.dumps(payload))

    def test_response_assistant_image_is_not_replayed(self):
        out = parse_completion(response({"content": [
            {"type": "text", "text": "I will click."},
            {"type": "image_url", "image_url": {"url": "old-img"}}],
            "images": [{"type": "image_url", "image_url": {"url": "provider-img"}}],
            "tool_calls": [computer()]}), None, 1)
        self.assertNotIn("images", out["transcript_delta"][0])
        # The caller may restore an older checkpoint containing historical imagery.
        out["transcript_delta"][0]["images"] = [{"url": "stored-img"}]
        out["transcript_delta"][1]["content"] = [
            {"type": "text", "text": "Click accepted."},
            {"type": "input_image", "image_url": "stored-tool-img"}]
        payload = build_request("a", "Goal", self.frame, out["transcript_delta"])
        for obsolete in ("old-img", "provider-img", "stored-img", "stored-tool-img"):
            self.assertNotIn(obsolete, json.dumps(payload))
        self.assertIn("I will click.", json.dumps(payload))

    def test_retryable_failures_retry_the_same_tool_request_without_limits(self):
        replies = [(429, {"error": {"message": "rate limit"}}, {"retry-after-ms": "1"}),
                   (502, {"error": "gateway"}, {"retry-after-ms": "1"}),
                   (200, response({"tool_calls": [computer()]}), {})]
        with endpoint(replies) as (policy, requests):
            result = policy.predict("Craft.", self.frame)
        self.assertEqual(len(requests), 3)
        self.assertTrue(all(request == requests[0] for request in requests))
        self.assertEqual(set(requests[0][1]), {"model", "messages", "tools", "tool_choice"})
        self.assertEqual(result["action"], self.action)
        self.assertEqual(result["attempts"], 3)

    def test_error_does_not_expose_upstream_body(self):
        replies = [(401, {"error": {"message": "fixture-token"}}, {"x-request-id": "req-2"})]
        with endpoint(replies) as (policy, _), self.assertRaises(VisionAPIError) as caught:
            policy.predict("Craft.", self.frame)
        self.assertNotIn("fixture-token", str(caught.exception))
        self.assertEqual(caught.exception.status, 401)
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(caught.exception.request_id, "req-2")

    def test_redirect_is_not_followed(self):
        replies = [(307, {}, {"location": "/unintended"})]
        with endpoint(replies) as (policy, requests), self.assertRaises(VisionAPIError) as caught:
            policy.predict("Craft.", self.frame)
        self.assertEqual(caught.exception.status, 307)
        self.assertEqual(len(requests), 1)
