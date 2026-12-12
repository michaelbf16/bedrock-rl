"""Stateless screenshot-to-click policy for an OpenAI-compatible Responses API."""

from __future__ import annotations

import copy

from bedrock_rl.eval.openai_vision import (
    CLICK_INSTRUCTIONS, COMPUTER_TOOL, OBSERVATION,
    VisionAPIError, _image_part, _parse_calls, _text_history_message,
)


def build_request(model, prompt, image, transcript=(), *, reasoning_effort=None):
    """Replay prior output items and tool results with only the current screenshot."""
    inputs = [_text_history_message(item) for item in transcript]
    inputs.append({"role": "user", "content": [
        {"type": "input_text", "text": OBSERVATION},
        {"type": "input_image", "image_url": _image_part(image)["image_url"]["url"]},
    ]})
    inputs[0]["content"][0]["text"] = prompt + "\n\n" + CLICK_INSTRUCTIONS
    tool = {"type": "function", **copy.deepcopy(COMPUTER_TOOL["function"]), "strict": False}
    request = {"model": model, "input": inputs, "tools": [tool], "tool_choice": "auto",
               "store": False, "include": ["reasoning.encrypted_content"]}
    if reasoning_effort is not None:
        request["reasoning"] = {"effort": reasoning_effort}
    return request


def _function_item(item):
    """Adapt the wire format for the shared action validator and tool feedback."""
    return {"type": "function", "id": item.get("call_id"),
            "status": item.get("status", "completed"),
            "function": {"name": item.get("name"), "arguments": item.get("arguments")}}


def parse_completion(result, request_id, attempts):
    """Return ordered click slots, replayable input items and usage in the common policy format."""
    output = result.get("output") if isinstance(result, dict) else None
    status = result.get("status") if isinstance(result, dict) else None
    details = result.get("incomplete_details") if isinstance(result, dict) else None
    if (not isinstance(output, list) or status not in ("completed", "incomplete")
            or (details is not None and not isinstance(details, dict))
            or result.get("error") or any(not isinstance(item, dict) for item in output)):
        raise VisionAPIError("Vision endpoint returned an invalid Responses envelope",
                             retryable=True, request_id=request_id, attempts=attempts)
    # Save the image-free observation alongside each turn, including text-only turns.
    delta = [{"role": "user", "content": [{"type": "input_text", "text": OBSERVATION}]}]
    functions = []
    function_ids = set()
    for raw in output:
        kind = raw.get("type")
        if kind == "function_call":
            item = copy.deepcopy(raw)
        elif not kind and any(key in raw for key in ("call_id", "name", "arguments")):
            item = {"type": "function_call", "call_id": raw.get("call_id"), "name": "invalid_tool_call",
                    "arguments": "{}"}
        elif isinstance(kind, str) and (kind.endswith("_call") or kind == "mcp_approval_request"):
            # This endpoint returned a tool outside the advertised function schema.
            # Pair its rejection as a function result without fabricating built-in output.
            item = {"type": "function_call", "call_id": raw.get("call_id"),
                    "name": kind, "arguments": "{}"}
        elif isinstance(kind, str) and kind:
            # Includes assistant commentary, reasoning, and opaque continuation items.
            delta.append(_text_history_message(raw))
            continue
        else:
            raise VisionAPIError("Vision endpoint returned an untyped Responses output item",
                                 retryable=True, request_id=request_id, attempts=attempts)
        # Inline function calls can omit their provider-assigned item ID. Reusing
        # it on two items would make a repaired duplicate call impossible to replay.
        if "id" in item:
            item_id = item["id"]
            if not isinstance(item_id, str) or not item_id or item_id in function_ids:
                item.pop("id")
            else:
                function_ids.add(item_id)
        functions.append(item)
        delta.append(item)
    calls = [_function_item(item) for item in functions]
    actions, parsed = _parse_calls({"tool_calls": calls}, result.get("id") or request_id)
    if status == "incomplete" and not any(actions):
        raise VisionAPIError("Vision endpoint interrupted the response before any complete click",
                             retryable=True, request_id=request_id, attempts=attempts)
    for item, call, feedback in zip(functions, parsed[0].get("tool_calls", []), parsed[1:]):
        item.update(call_id=call["id"], name=call["function"]["name"],
                    arguments=call["function"]["arguments"])
        delta.append({"type": "function_call_output", "call_id": call["id"],
                      "output": feedback["content"]})
    usage = result.get("usage")
    fields = {"input_tokens": "prompt_tokens", "output_tokens": "completion_tokens",
              "total_tokens": "total_tokens", "input_tokens_details": "prompt_tokens_details",
              "output_tokens_details": "completion_tokens_details"}
    return {"actions": actions, "action": actions[0] if actions else None, "transcript_delta": delta,
            "usage": {fields[k]: v for k, v in usage.items() if k in fields}
                     if isinstance(usage, dict) else {},
            "request_id": request_id, "response_id": result.get("id"),
            "model": result.get("model"), "finish_reason": (details or {}).get("reason") or status,
            "attempts": attempts}
