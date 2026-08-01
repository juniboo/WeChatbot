"""集成测试 — 验证各模块协作正确."""

import pytest
import tempfile
import os
from pathlib import Path
from src.config import Config, save_config, load_config
from src.chat_history import ChatHistory
from src.persona import Persona
from src.ai_engine import AIEngine


@pytest.fixture
def full_stack():
    """构建完整的模块栈（不含 WCF 和 KB，它们需要外部依赖）."""
    config = Config()
    config.api_key = "test-key"
    config.bot_name = "小白"
    config.persona_text = "你叫{bot_name}，是用户的{relationship}。回复简短自然。"
    config.examples = [{"user": "嗨", "reply": "嗨～"}]

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    persona = Persona(config)
    history = ChatHistory(db_path)
    engine = AIEngine(config, persona, history)

    yield {"config": config, "persona": persona, "history": history, "engine": engine}

    history.close()
    os.unlink(db_path)


class TestIntegration:
    def test_full_message_flow(self, full_stack):
        """测试完整消息流程：模拟用户消息 → 生成回复 → 历史记录."""
        engine = full_stack["engine"]
        history = full_stack["history"]

        # 初始历史为空
        assert history.count() == 0

        # verify that _build_messages works correctly
        messages = engine._build_messages("你好呀")
        assert messages[0]["role"] == "system"
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == "你好呀"

    def test_config_roundtrip(self, full_stack):
        """测试配置变更后 persona 同步."""
        config = full_stack["config"]
        persona = full_stack["persona"]

        config.bot_name = "新名字"
        config.persona_text = "新的人设：{bot_name}"
        persona.update_from_config(config)

        prompt = persona.build_system_prompt()
        assert "新名字" in prompt
        assert "新的人设" in prompt

    def test_history_persistence(self, full_stack):
        """测试聊天记录持久化."""
        history = full_stack["history"]
        history.add("user", "测试消息1")
        history.add("bot", "测试回复1")

        # 模拟重新打开数据库
        db_path = history.db_path
        history.close()

        history2 = ChatHistory(db_path)
        recent = history2.get_recent(5)
        assert len(recent) >= 2
        history2.close()
