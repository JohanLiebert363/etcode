"""Tests for the Etcode first-run setup. No real hardware or Ollama is required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from etcode import config, setup


class SetupRecommendationTests(unittest.TestCase):
    def test_recommends_14b_only_with_large_gpu_and_ram(self):
        model, _ = setup.recommend_model({"ram_gb": 32, "ram_available_gb": 28,
                                          "vram_gb": 16, "vram_free_gb": 15,
                                          "disk_free_gb": 50})
        self.assertEqual(model, "qwen2.5-coder:14b")

    def test_recommends_7b_for_11gb_gpu_and_16gb_ram(self):
        model, _ = setup.recommend_model({"ram_gb": 16, "ram_available_gb": 14,
                                          "vram_gb": 11, "vram_free_gb": 10,
                                          "disk_free_gb": 50})
        self.assertEqual(model, "qwen2.5-coder:7b")

    def test_recommends_3b_for_8gb_ram(self):
        model, _ = setup.recommend_model({"ram_gb": 8, "ram_available_gb": 7,
                                          "vram_gb": None, "disk_free_gb": 20})
        self.assertEqual(model, "qwen2.5-coder:3b")

    def test_warns_about_low_disk(self):
        _, reason = setup.recommend_model({"ram_gb": 16, "vram_gb": 8, "disk_free_gb": 5})
        self.assertIn("less than 10 GiB", reason)

    def test_free_gpu_memory_limits_recommendation(self):
        model, _ = setup.recommend_model({"ram_gb": 32, "ram_available_gb": 28,
                                          "vram_gb": 24, "vram_free_gb": 5,
                                          "disk_free_gb": 50})
        self.assertEqual(model, "qwen2.5-coder:7b")


class SettingsTests(unittest.TestCase):
    def test_settings_merge_preserves_existing_preferences(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text(json.dumps({"theme": "dark", "models": {"openai": "openai/test"}}))
            with mock.patch.object(config, "SETTINGS_FILE", path):
                config.save_settings({"setup_completed": True, "models": {"ollama": "ollama_chat/test"}})
            saved = json.loads(path.read_text())
            self.assertTrue(saved["setup_completed"])
            self.assertEqual(saved["theme"], "dark")
            self.assertEqual(saved["models"]["openai"], "openai/test")


if __name__ == "__main__":
    unittest.main()
