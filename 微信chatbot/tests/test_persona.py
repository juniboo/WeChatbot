import pytest
from src.config import Config
from src.persona import Persona


@pytest.fixture
def sample_config():
    config = Config()
    config.bot_name = "测试机器人"
    config.user_name = "测试用户"
    config.relationship = "损友"
    config.persona_text = "你是一个幽默的{bot_name}，和{user_name}是{relationship}。"
    config.examples = [
        {"user": "你好", "reply": "哟，稀客啊 👋"},
        {"user": "再见", "reply": "滚吧不送 😏"},
    ]
    return config


class TestPersona:
    def test_build_system_prompt(self, sample_config):
        persona = Persona(sample_config)
        prompt = persona.build_system_prompt()
        assert "测试机器人" in prompt
        assert "测试用户" in prompt
        assert "损友" in prompt

    def test_build_system_prompt_with_kb(self, sample_config):
        persona = Persona(sample_config)
        prompt = persona.build_system_prompt(kb_context="参考风格：傲娇毒舌")
        assert "参考风格：傲娇毒舌" in prompt

    def test_get_few_shot_messages(self, sample_config):
        persona = Persona(sample_config)
        messages = persona.get_few_shot_messages()
        assert len(messages) == 4  # 2 对 = 4 条消息
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "你好"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "哟，稀客啊 👋"

    def test_empty_examples(self):
        config = Config()
        config.examples = []
        persona = Persona(config)
        messages = persona.get_few_shot_messages()
        assert messages == []

    def test_update_from_config(self, sample_config):
        persona = Persona(sample_config)
        new_config = Config()
        new_config.persona_text = "全新人设"
        persona.update_from_config(new_config)
        prompt = persona.build_system_prompt()
        assert "全新人设" in prompt
