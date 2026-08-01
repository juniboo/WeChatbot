import pytest
import tempfile
import os
from src.config import Config
from src.persona import Persona
from src.chat_history import ChatHistory
from src.ai_engine import AIEngine


@pytest.fixture
def engine():
    config = Config()
    config.api_key = "test-key"
    config.bot_name = "小白"
    config.persona_text = "你叫{bot_name}，一个温柔的聊天伙伴。"
    config.examples = [{"user": "嗨", "reply": "嗨～今天怎么样？"}]

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    persona = Persona(config)
    history = ChatHistory(db_path)
    engine = AIEngine(config, persona, history)
    yield engine
    history.close()
    os.unlink(db_path)


class TestAIEngine:
    def test_build_messages_structure(self, engine):
        """测试消息组装结构是否正确."""
        messages = engine._build_messages("你好呀")
        # 第一条必须是 system
        assert messages[0]["role"] == "system"
        assert "小白" in messages[0]["content"]
        # few-shot 示例
        roles = [m["role"] for m in messages]
        assert "user" in roles[1:]
        # 最后一条是当前用户消息
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == "你好呀"

    def test_build_messages_includes_history(self, engine):
        """测试上下文包含历史消息."""
        engine.history.add("user", "今天天气真好")
        engine.history.add("bot", "是呀，适合出去玩～")
        messages = engine._build_messages("我想出门")
        contents = [m["content"] for m in messages]
        assert "今天天气真好" in contents
        assert "是呀，适合出去玩～" in contents

    def test_build_messages_respects_max_history(self, engine):
        """测试历史消息数量限制."""
        for i in range(20):
            engine.history.add("user", f"消息{i}")
            engine.history.add("bot", f"回复{i}")
        messages = engine._build_messages("新消息")
        # system(1) + few_shot(2) + max_history*2(20) + current(1) = 24
        assert len(messages) <= 24

    def test_truncate_long_reply(self, engine):
        """测试回复截断."""
        long_reply = "啊" * 600
        truncated = engine._truncate_reply(long_reply, max_length=500)
        assert len(truncated) == 500
        assert truncated.endswith("…")

    def test_short_reply_not_truncated(self, engine):
        """短回复不应该被截断."""
        short = "好的"
        result = engine._truncate_reply(short, max_length=500)
        assert result == short
