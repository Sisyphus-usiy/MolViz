"""AI settings and tool continuation checks. No network or personal configs."""
import tempfile
import unittest
from pathlib import Path
from molviz.ai.config import AIConfig, load_config, save_config, effort_options
from molviz.ai.client import AIClient, AIError
from molviz.ai.agent import Agent


class Effort(unittest.TestCase):
    def test_wire(self):
        calls = []
        def respond(url, headers, body, timeout):
            calls.append(body)
            return {"choices": [{"message": {"content": "ok"}}]}
        for url in ("https://api.deepseek.com/v1", "https://api.openai.com/v1",
                    "https://example.invalid/v1"):
            for effort in effort_options(url):
                cfg = AIConfig(base_url=url, api_key="dummy", reasoning_effort=effort)
                AIClient(cfg, respond).chat([])
                body = calls[-1]
                if effort == "default":
                    self.assertNotIn("reasoning_effort", body)
                    self.assertNotIn("thinking", body)
                    self.assertIn("temperature", body)
                    continue
                self.assertNotIn("temperature", body)
                if "deepseek" in url:
                    self.assertEqual(body["thinking"]["type"],
                                     "disabled" if effort == "none" else "enabled")
                    if effort == "none":
                        self.assertNotIn("reasoning_effort", body)
                        continue
                else:
                    self.assertNotIn("thinking", body)
                self.assertEqual(body["reasoning_effort"], effort)
                self.assertEqual("max_completion_tokens" in body, "openai.com" in url)
        with self.assertRaises(AIError):
            AIClient(AIConfig(api_key="dummy", reasoning_effort="invalid"), respond).chat([])

    def test_config(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "test.json")
            save_config(path=path, extra={"temperature": .3})
            self.assertEqual(load_config(path, env={}).reasoning_effort, "default")
            save_config(path=path, extra={"reasoning_effort": "max"})
            cfg = load_config(path, env={})
            self.assertEqual((cfg.reasoning_effort, cfg.temperature), ("max", .3))

    def test_continuation(self):
        bodies = []
        def respond(url, headers, body, timeout):
            bodies.append(body)
            message = {"content": "ok"}
            if len(bodies) == 1:
                message = {"reasoning_content": "test-marker", "tool_calls": [
                    {"id":"1", "type":"function", "function":{"name":"missing", "arguments":"{}"}}]}
            return {"choices":[{"message":message}]}
        cfg = AIConfig(api_key="dummy", reasoning_effort="high")
        result = Agent(cfg, [], client=AIClient(cfg, respond)).ask("offline")
        self.assertEqual(bodies[1]["messages"][-2]["reasoning_content"], "test-marker")
        self.assertNotIn("test-marker", str(result))
        self.assertEqual(result["text"], "ok")


if __name__ == "__main__":
    unittest.main()
