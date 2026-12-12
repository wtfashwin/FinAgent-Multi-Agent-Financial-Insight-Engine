"""The Groq model id comes from one setting. dotenv is stubbed; no key or network is used."""
import importlib
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_config(env):
    with patch.dict(sys.modules, {"dotenv": MagicMock()}), patch.dict(os.environ, env, clear=True):
        sys.modules.pop("config", None)
        module = importlib.import_module("config")
        sys.modules.pop("config", None)
    return module


class GroqModelTests(unittest.TestCase):
    def test_default_is_not_a_retired_id(self):
        config = load_config({})
        retired = {"mixtral-8x7b-32768", "moonshotai/kimi-k2-instruct-0905", "llama-3.1-70b-versatile"}
        self.assertEqual(config.Config.LLM_MODEL, "openai/gpt-oss-120b")
        self.assertEqual(config.Config.FREE_MODELS["groq"], config.Config.LLM_MODEL)
        self.assertNotIn(config.Config.LLM_MODEL, retired)

    def test_env_var_changes_every_use(self):
        config = load_config({"GROQ_MODEL": "some/other-model"})
        self.assertEqual(config.Config.LLM_MODEL, "some/other-model")
        self.assertEqual(config.Config.FREE_MODELS["groq"], "some/other-model")


if __name__ == "__main__":
    unittest.main()
