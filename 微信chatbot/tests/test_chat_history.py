import pytest
import tempfile
import os
from src.chat_history import ChatHistory


@pytest.fixture
def history():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    h = ChatHistory(db_path)
    yield h
    h.close()
    os.unlink(db_path)


class TestChatHistory:
    def test_add_and_retrieve(self, history):
        history.add("user", "今天好累啊")
        history.add("bot", "怎么啦宝，跟我说说 🥺")
        recent = history.get_recent(2)
        assert len(recent) == 2
        assert recent[0]["sender"] == "user"
        assert recent[0]["content"] == "今天好累啊"
        assert recent[1]["sender"] == "bot"

    def test_get_recent_respects_limit(self, history):
        for i in range(20):
            history.add("user", f"消息{i}")
        recent = history.get_recent(10)
        assert len(recent) == 10  # 只要最近10条

    def test_search(self, history):
        history.add("user", "今天天气真好")
        history.add("bot", "是的呢！适合出去玩")
        history.add("user", "今天好累啊不想动")
        results = history.search("天气")
        assert len(results) == 1
        assert "天气" in results[0]["content"]

    def test_count(self, history):
        assert history.count() == 0
        history.add("user", "hi")
        history.add("bot", "hello")
        assert history.count() == 2

    def test_export(self, history):
        history.add("user", "hello")
        history.add("bot", "hi there")
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            export_path = f.name
        try:
            history.export(export_path)
            with open(export_path, "r", encoding="utf-8") as f:
                content = f.read()
            assert "hello" in content
            assert "hi there" in content
        finally:
            os.unlink(export_path)
