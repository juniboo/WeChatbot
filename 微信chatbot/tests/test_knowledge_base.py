import pytest
import tempfile
import os
from pathlib import Path
from src.config import Config
from src.knowledge_base import KnowledgeBase


@pytest.fixture
def kb():
    import gc
    config = Config()
    config.kb_enabled = True
    with tempfile.TemporaryDirectory() as tmpdir:
        kb = KnowledgeBase(config, data_dir=tmpdir)
        yield kb
        kb.close()
        gc.collect()


def create_temp_txt(dir_path: str, name: str, content: str) -> str:
    file_path = Path(dir_path) / name
    file_path.write_text(content, encoding="utf-8")
    return str(file_path)


class TestKnowledgeBase:
    def test_add_and_search(self, kb):
        """测试添加文件后可以检索到."""
        with tempfile.TemporaryDirectory() as tmpdir:
            txt_path = create_temp_txt(
                tmpdir, "test.txt",
                "小白是一个温柔体贴的女生，喜欢用颜文字和emoji聊天。她说话总是带着笑意。"
            )
            kb.add_file(txt_path)

        results = kb.search("温柔体贴")
        assert len(results) > 0

    def test_list_files(self, kb):
        """测试文件列表."""
        with tempfile.TemporaryDirectory() as tmpdir:
            create_temp_txt(tmpdir, "style1.txt", "温柔体贴的学姐")
            create_temp_txt(tmpdir, "style2.txt", "毒舌傲娇的朋友")
            kb.add_file(Path(tmpdir) / "style1.txt")
            kb.add_file(Path(tmpdir) / "style2.txt")

        files = kb.list_files()
        assert "style1.txt" in files
        assert "style2.txt" in files

    def test_remove_file(self, kb):
        """测试删除文件."""
        with tempfile.TemporaryDirectory() as tmpdir:
            create_temp_txt(tmpdir, "remove_me.txt", "测试内容")
            kb.add_file(Path(tmpdir) / "remove_me.txt")

        assert "remove_me.txt" in kb.list_files()
        kb.remove_file("remove_me.txt")
        assert "remove_me.txt" not in kb.list_files()

    def test_search_empty_kb(self, kb):
        """测试空知识库搜索返回空字符串."""
        result = kb.search("任何内容")
        assert result == ""

    def test_file_size_limit(self, kb):
        """测试超过 10MB 的文件应报错."""
        with tempfile.TemporaryDirectory() as tmpdir:
            big_path = Path(tmpdir) / "big.txt"
            # 写一个 11MB 的文件
            with open(big_path, "wb") as f:
                f.write(b"x" * (11 * 1024 * 1024))
            with pytest.raises(ValueError, match="文件过大"):
                kb.add_file(str(big_path))

    def test_remove_large_file_full_cleanup(self, kb):
        """测试含>1000个块的大文件删除后完全清空，无残留向量."""
        # 生成约 1200 个段落，确保超过 1000 个块
        paragraphs = []
        for i in range(1200):
            paragraphs.append(f"段落{i}：" + "知识库测试文本数据" * 30)
        big_content = "\n\n".join(paragraphs)

        with tempfile.TemporaryDirectory() as tmpdir:
            big_path = create_temp_txt(tmpdir, "big_chunks.txt", big_content)
            kb.add_file(big_path)

        # 确认已索引且可检索
        assert "big_chunks.txt" in kb.list_files()
        results = kb.search("知识库测试")
        assert len(results) > 0

        # 删除文件后，搜索应返回空（所有块已清除）
        kb.remove_file("big_chunks.txt")
        assert "big_chunks.txt" not in kb.list_files()
        assert kb.search("知识库测试") == ""
