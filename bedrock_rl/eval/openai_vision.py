"""Screenshot-to-click policy using the OpenAI Python SDK."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from io import BytesIO
from urllib.parse import urlsplit

from bedrock_rl.core.tools import ToolCall, ToolResult
from bedrock_rl.core.messages import (data_image_part, decode_data_image_url,
                                      image_url_part, text_part)


DEFAULT_BASE_URL = "https://api.openai.com/v1"
CLICK_INSTRUCTIONS = (
    "Use the computer tool for clicks. Choose how many clicks to request before the next screenshot. "
    "They run in the order you request them. Finish without a tool call when you are done. "
    "Coordinates are integers from 0 to 1000, with [0,0] at the top left "
    "and [1000,1000] at the bottom right."
)

COMPUTER_TOOL = {
    "type": "function",
    "function": {
        "name": "computer",
        "description": "Make one mouse click on the current screenshot.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["left_click", "right_click"]},
                "coordinate": {
                    "type": "array", "minItems": 2, "maxItems": 2,
                    "items": {"type": "integer", "minimum": 0, "maximum": 1000},
                    "description": "[x,y] relative to the screenshot.",
                },
            },
            "required": ["action", "coordinate"],
            "additionalProperties": False,
        },
    },
}
OBSERVATION = "Choose your next clicks using the current screenshot."

_TOOL_FEEDBACK = {
    "executed": "Click accepted.",
    "invalid": ("Invalid tool call. No click executed. Use computer with a left or right click "
                "and two integer coordinates from 0 to 1000."),
    "skipped_solved": "Click skipped because the episode was already solved.",
    "skipped_limit": "Click skipped because the move limit was reached.",
}


class VisionAPIError(RuntimeError):
    """A provider or transport failure. The caller may resume this turn."""

    def __init__(self, reason, *, status=None, retryable=False,
                 request_id=None, attempts=1):
        super().__init__(reason)
        self.status = status
        self.retryable = retryable
        self.request_id = request_id
        self.attempts = attempts


def _image_part(image):
    if isinstance(image, str):
        decode_data_image_url(image)
        return image_url_part(image)
    if isinstance(image, bytes):
        return data_image_part(image)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return data_image_part(buffer.getvalue())


def _text_history_message(message):
    message = copy.deepcopy(message)
    message.pop("images", None)
    for field in ("content", "output"):
        parts = message.get(field)
        if isinstance(parts, list):
            message[field] = [part for part in parts if not (
                isinstance(part, dict) and part.get("type") in
                ("image", "image_url", "input_image", "output_image"))]
    return message


def build_request(model, prompt, image, transcript=(), *, reasoning_effort=None):
    """Construct one Chat Completions request using only the latest image."""
    messages = []
    first = prompt + "\n\n" + CLICK_INSTRUCTIONS
    for previous in transcript:
        role = previous["role"]
        if role == "assistant":
            messages.append({"role": "user", "content": OBSERVATION if messages else first})
        elif role != "tool":
            raise ValueError("the saved transcript must contain assistant and tool messages")
        messages.append(_text_history_message(previous))
    messages.append({"role": "user", "content": [
        text_part(OBSERVATION if messages else first), _image_part(image)]})
    request = {"model": model, "tools": [copy.deepcopy(COMPUTER_TOOL)],
               "tool_choice": "auto", "messages": messages}
    if reasoning_effort is not None:
        request["reasoning_effort"] = reasoning_effort
    return request


def _click(call):
    if (not isinstance(call, dict) or call.get("type") != "function"
            or not isinstance(call.get("id"), str) or not call["id"]):
        return None
    try:
        parsed = ToolCall.from_openai(call)
    except (TypeError, ValueError):
        return None
    args = parsed.arguments
    if parsed.name != "computer" or set(args) != {"action", "coordinate"}:
        return None
    xy = args["coordinate"]
    if (args["action"] not in ("left_click", "right_click")
            or not isinstance(xy, list) or len(xy) != 2
            or any(type(n) is not int or not 0 <= n <= 1000 for n in xy)):
        return None
    return args


def _parse_calls(message, response_id):
    # Preserve opaque provider continuation fields on both messages and calls.
    # Never extract or interpret them as actions or conversation text.
    assistant = _text_history_message(message)
    assistant["role"] = "assistant"
    calls = assistant.get("tool_calls")
    malformed_list = calls is not None and not isinstance(calls, list)
    if malformed_list:
        calls = [calls]
    legacy = assistant.pop("function_call", None)
    if legacy is not None:
        # Deprecated function_call lacks the ID needed to execute and pair an action.
        calls = [*(calls or []), {"type": "function", "function": legacy}]
    if not calls:
        assistant.pop("tool_calls", None)
        if assistant.get("content") is None:
            assistant["content"] = ""
        return [], [assistant]
    assistant["tool_calls"] = calls
    assistant.setdefault("content", None)
    actions = []
    delta = [assistant]
    used_ids = set()
    provided_ids = {call["id"] for call in calls
                    if isinstance(call, dict) and isinstance(call.get("id"), str)}
    for i, original in enumerate(calls):
        call = original if isinstance(original, dict) else {}
        call_id = call.get("id")
        unique_id = isinstance(call_id, str) and bool(call_id) and call_id not in used_ids
        action = (_click(call) if unique_id and not malformed_list
                  and call.get("status", "completed") == "completed" else None)
        actions.append(action)
        if not unique_id:
            # Even malformed calls need distinct IDs for their tool error messages.
            suffix = hashlib.sha256(str(response_id).encode()).hexdigest()[:12]
            call_id = f"call_invalid_{suffix}_{i}"
            while call_id in used_ids or call_id in provided_ids:
                call_id += "_"
            call["id"] = call_id
        used_ids.add(call_id)
        if call.get("type") != "custom":
            call["type"] = "function"
            fn = call.get("function")
            if not isinstance(fn, dict):
                fn = call["function"] = {}
            if not isinstance(fn.get("name"), str) or not fn["name"]:
                fn["name"] = "invalid_tool_call"
            if not isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.dumps(fn.get("arguments", {}), separators=(",", ":"))
        calls[i] = call
        feedback = "Click requested." if action is not None else _TOOL_FEEDBACK["invalid"]
        delta.append(ToolResult(feedback).message(call_id))
    return actions, delta


def complete_turn(decision, outcomes):
    """Pair each tool result with its actual execution status, preserving the prediction."""
    if len(outcomes) != len(decision["actions"]):
        raise ValueError("Every requested tool call requires an execution outcome")
    delta = copy.deepcopy(decision["transcript_delta"])
    for index, outcome in enumerate(outcomes, start=len(delta) - len(outcomes)):
        item = delta[index]
        if item.get("role") == "tool":
            item["content"] = _TOOL_FEEDBACK[outcome]
        elif item.get("type") == "function_call_output":
            item["output"] = _TOOL_FEEDBACK[outcome]
        else:
            raise ValueError("Saved transcript is missing its paired tool result")
    return delta


def parse_completion(result, request_id, attempts):
    """Parse all tool calls in order and preserve the complete conversation turn."""
    choices = result.get("choices") if isinstance(result, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
    message = choice.get("message") if isinstance(choice, dict) else None
    if (not isinstance(finish_reason, str) or not finish_reason or finish_reason == "error"
            or result.get("error") or choice.get("error")
            or not isinstance(message, dict) or not message
            or message.get("role", "assistant") != "assistant"):
        raise VisionAPIError("Vision endpoint returned an invalid completion envelope",
                             retryable=True, request_id=request_id, attempts=attempts)
    actions, delta = _parse_calls(message, result.get("id") or request_id)
    finished = finish_reason == "stop" or (bool(actions) and finish_reason in ("tool_calls", "function_call"))
    if not finished and not any(actions):
        raise VisionAPIError("Vision endpoint did not finish the turn or return a complete click",
                             retryable=True, request_id=request_id, attempts=attempts)
    usage = result.get("usage", {})
    if not isinstance(usage, dict):
        usage = {}
    usage_fields = ("prompt_tokens", "completion_tokens", "total_tokens",
                    "prompt_tokens_details", "completion_tokens_details")
    return {"actions": actions, "action": actions[0] if actions else None,
            "transcript_delta": delta,
            "usage": {k: usage[k] for k in usage_fields if k in usage},
            "request_id": request_id, "response_id": result.get("id"),
            "model": result.get("model"), "finish_reason": finish_reason,
            "attempts": attempts}


def resolve_model_api(model, requested_api=None, base_url=None):
    """Select the API once, before any request or transcript is constructed."""
    if requested_api is not None:
        if requested_api not in ("responses", "chat-completions"):
            raise ValueError("api must be responses or chat-completions")
        return requested_api
    url = base_url if base_url is not None else os.environ.get("OPENAI_BASE_URL", "")
    path = urlsplit(url).path.rstrip("/")
    if path.endswith("/responses"):
        return "responses"
    if path.endswith("/chat/completions"):
        return "chat-completions"
    name = model.lower().removeprefix("openai/")
    gpt = re.match(r"^gpt-(\d+)(?:[.-]|$)", name)
    if (gpt and int(gpt[1]) >= 5) or re.match(r"^o[1-9]\d*(?:[.-]|$)", name):
        return "responses"
    return "chat-completions"


class OpenAIVisionPolicy:
    """Request ordered tool calls from a task, its current screenshot and its transcript."""

    complete_turn = staticmethod(complete_turn)

    def __init__(self, model, *, api=None, timeout=120, retries=3, reasoning_effort=None):
        try:
            from openai import DefaultHttpxClient, OpenAI
        except ModuleNotFoundError as exc:
            if exc.name != "openai":
                raise
            raise ImportError("Install bedrock-rl[data] to evaluate a vision model.") from None

        configured_base = os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL)
        base = configured_base.rstrip("/")
        parts = urlsplit(base)
        local_http = parts.scheme == "http" and parts.hostname in ("127.0.0.1", "::1", "localhost")
        if (not parts.hostname or not (parts.scheme == "https" or local_http)
                or parts.username is not None or parts.password is not None
                or parts.query or parts.fragment):
            raise ValueError("OPENAI_BASE_URL must be an HTTPS endpoint or loopback HTTP")
        if type(retries) is not int or retries < 0 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid retry count or timeout")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.checkpoint_settings = {"base_url": configured_base, "action_protocol": "ordered_computer_tools"}
        self.api = resolve_model_api(model, api, base)
        for suffix in ("/chat/completions", "/responses"):
            if base.endswith(suffix):
                base = base[:-len(suffix)]
                break
        self._client = OpenAI(base_url=base,
                              timeout=timeout, max_retries=retries,
                              http_client=DefaultHttpxClient(follow_redirects=False))
        if self.api == "responses":
            from . import responses_vision
            self._build = responses_vision.build_request
            self._parse = responses_vision.parse_completion
            self._create = self._client.responses.with_raw_response.create
        else:
            self._build = build_request
            self._parse = parse_completion
            self._create = self._client.chat.completions.with_raw_response.create

    def close(self):
        self._client.close()

    def _request_id(self, headers):
        value = headers.get("x-request-id") or headers.get("request-id")
        return (value if value and self._client.api_key not in value
                and re.fullmatch(r"[\w.:/-]{1,200}", value) else None)

    def predict(self, prompt, image, *, transcript=()):
        from openai import APIConnectionError, APIStatusError

        payload = self._build(self.model, prompt, image, transcript,
                              reasoning_effort=self.reasoning_effort)
        try:
            response = self._create(**payload)
        except APIStatusError as exc:
            status = exc.status_code
            retryable = status in (408, 409, 429) or status >= 500
            raise VisionAPIError(f"Vision endpoint returned HTTP {status}", status=status,
                                 retryable=retryable and exc.code != "insufficient_quota",
                                 request_id=self._request_id(exc.response.headers),
                                 attempts=1 + int(exc.request.headers.get("x-stainless-retry-count", 0))) from None
        except APIConnectionError as exc:
            raise VisionAPIError("Vision endpoint connection failed", retryable=True,
                                 attempts=1 + int(exc.request.headers.get("x-stainless-retry-count", 0))) from None
        request_id = self._request_id(response.headers)
        attempts = response.retries_taken + 1
        try:
            # Preserve provider-specific continuation fields exactly as they arrived.
            body = response.http_response.json()
        except ValueError:
            raise VisionAPIError("Vision endpoint returned invalid JSON", retryable=True,
                                 request_id=request_id, attempts=attempts) from None
        return self._parse(body, request_id, attempts)
