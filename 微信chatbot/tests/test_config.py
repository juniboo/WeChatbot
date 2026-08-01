import pytest
import tempfile
import os
from src.config import Config, load_config, save_config, create_default_config


class TestConfig:
    def test_create_default_config(self):
        config = Config()
        assert config.bot_name == "小白"
        assert config.model == "deepseek-chat"
        assert config.max_history == 10
        assert config.max_reply_length == 500

    def test_save_and_load_config(self):
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False, mode="w") as f:
            path = f.name

        try:
            config = Config(bot_name="测试", user_name="小明")
            save_config(config, path)
            loaded = load_config(path)
            assert loaded.bot_name == "测试"
            assert loaded.user_name == "小明"
        finally:
            os.unlink(path)

    def test_create_default_config_file(self):
        with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
            path = f.name
        try:
            config = create_default_config(path)
            assert os.path.exists(path)
            loaded = load_config(path)
            assert loaded.bot_name == "小白"
        finally:
            os.unlink(path)
