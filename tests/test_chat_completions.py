from io import BytesIO
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bedrock_rl.adapters.chat_completions import ChatCompletionsModel
from bedrock_rl.core.harness import ToolHarness


class ChatCompletionsAuthenticationTests(unittest.TestCase):
    def test_global_openai_key_is_not_sent_to_an_arbitrary_endpoint(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secret"}):
            model = ChatCompletionsModel("model", "https://example.com/v1")
        self.assertIsNone(model.api_key)

    def test_official_openai_endpoint_uses_the_standard_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "secret"}):
            model = ChatCompletionsModel(
                "model", "https://api.openai.com/v1")
        self.assertEqual(model.api_key, "secret")

    def test_custom_endpoint_key_requires_explicit_configuration(self):
        with patch.dict(os.environ, {"MY_SERVER_KEY": "custom"}):
            model = ChatCompletionsModel(
                "model", "https://example.com/v1",
                api_key_env="MY_SERVER_KEY")
        self.assertEqual(model.api_key, "custom")


class ChatCompletionsTrialTests(unittest.IsolatedAsyncioTestCase):
    async def run_trial(self, model):
        task = SimpleNamespace(name="fixture", instruction="Finish.")
        session = SimpleNamespace(close=Mock())
        try:
            return await ToolHarness(
                model, environment=lambda _: session).run(task)
        finally:
            session.close.assert_called_once()

    async def test_http_errors_and_unfinished_turns_are_not_scored(self):
        model = ChatCompletionsModel("fixture")
        stop = {"role": "assistant", "content": ""}
        choice = {"message": stop, "finish_reason": "stop"}
        error = {"message": "private provider details"}
        for result in (
            {}, stop, {"error": error}, {"choices": []},
            {"error": error, "choices": [choice]},
            {"choices": [dict(choice, error=error)]},
            {"choices": [dict(choice, message={})]},
            {"choices": [{"message": stop}]},
            *({"choices": [dict(choice, finish_reason=reason)]}
              for reason in (None, "error", "length", "content_filter", "tool_calls")),
        ):
            with self.subTest(result=result), patch(
                    "bedrock_rl.adapters.chat_completions.urlopen",
                    return_value=BytesIO(json.dumps(result).encode())), \
                    self.assertRaises(ValueError) as caught:
                await self.run_trial(model)
            self.assertNotIn(error["message"], str(caught.exception))
        response = json.dumps({"choices": [choice]}).encode()
        with patch("bedrock_rl.adapters.chat_completions.urlopen",
                   return_value=BytesIO(response)):
            trajectory = await self.run_trial(model)
        self.assertEqual(trajectory.messages[-1], stop)

    async def test_custom_models_can_return_bare_messages_or_envelopes(self):
        model = SimpleNamespace(complete=Mock())
        message = {"role": "assistant", "content": "Done"}
        for reply in (message, {"content": "Done"}, {
                "choices": [{"message": message, "finish_reason": "stop"}]}):
            model.complete.return_value = reply
            self.assertEqual((await self.run_trial(model)).messages[-1], message)
        for reply in ({"error": {"message": "provider failed"}},
                      {"choices": [{"message": message, "finish_reason": "error"}]}):
            model.complete.return_value = reply
            with self.assertRaises(ValueError):
                await self.run_trial(model)


if __name__ == "__main__":
    unittest.main()
