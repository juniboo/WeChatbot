"""知识库模块 — 文件向量化与语义检索."""

import shutil
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from src.config import Config

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB


class KnowledgeBase:
    """管理知识库：文件上传、向量化、语义检索."""

    def __init__(self, config: Config, data_dir: str = "data"):
        self.config = config
        self.data_dir = Path(data_dir)
        self.knowledge_dir = self.data_dir / "knowledge"
        self.chroma_dir = self.data_dir / "chroma"
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        # 初始化 ChromaDB
        self.chroma_client = chromadb.PersistentClient(
            path=str(self.chroma_dir)
        )
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="paraphrase-multilingual-MiniLM-L12-v2"
        )

        # 获取或创建 collection
        try:
            self.collection = self.chroma_client.get_collection(
                name="chatbot_knowledge",
                embedding_function=self.ef,
            )
        except Exception:
            self.collection = self.chroma_client.create_collection(
                name="chatbot_knowledge",
                embedding_function=self.ef,
            )

    def close(self) -> None:
        """释放 ChromaDB 资源，关闭文件句柄."""
        import gc
        try:
            self.chroma_client.close()
        except Exception:
            pass
        self.collection = None
        self.chroma_client = None
        gc.collect()

    def _split_text(self, text: str, chunk_size: int = 500) -> list[str]:
        """将文本按段落和长度切分为块."""
        paragraphs = text.split("\n\n")
        chunks = []
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) > chunk_size and current:
                chunks.append(current.strip())
                current = para
            else:
                current = (current + "\n\n" + para).strip()
        if current:
            chunks.append(current.strip())
        return chunks if chunks else [text[:chunk_size]]

    def add_file(self, file_path: str) -> None:
        """上传文件到知识库并建立索引."""
        file_path = Path(file_path)

        # 大小检查
        if file_path.stat().st_size > MAX_FILE_SIZE:
            raise ValueError(f"文件过大（>{MAX_FILE_SIZE // 1024 // 1024}MB），请拆分后上传。")

        # 复制到 knowledge 目录
        dest = self.knowledge_dir / file_path.name
        shutil.copy2(file_path, dest)

        # 读取并分块
        text = dest.read_text(encoding="utf-8")
        chunks = self._split_text(text)

        # 向量化并存储
        if chunks:
            ids = [f"{dest.name}_{i}" for i in range(len(chunks))]
            # 先删除该文件的旧索引
            self.collection.delete(ids=[f"{dest.name}_{i}" for i in range(1000)])
            self.collection.add(
                documents=chunks,
                ids=ids,
                metadatas=[{"source": dest.name} for _ in chunks],
            )

        # 更新配置中的文件列表
        if dest.name not in self.config.kb_files:
            self.config.kb_files.append(dest.name)

    def remove_file(self, file_name: str) -> None:
        """从知识库中删除文件."""
        # 删除本地文件
        file_path = self.knowledge_dir / file_name
        if file_path.exists():
            file_path.unlink()

        # 删除向量索引（删除前1000个可能的分块id）
        self.collection.delete(
            ids=[f"{file_name}_{i}" for i in range(1000)]
        )

        # 从配置中移除
        if file_name in self.config.kb_files:
            self.config.kb_files.remove(file_name)

    def search(self, query: str) -> str:
        """语义检索，返回相关文本片段的拼接结果."""
        if self.collection.count() == 0:
            return ""

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=3,
            )
            documents = results.get("documents", [[]])[0]

            if not documents:
                return ""

            return "\n---\n".join(documents)
        except Exception:
            return ""

    def list_files(self) -> list[str]:
        """返回知识库中已索引的文件名列表."""
        return [f.name for f in self.knowledge_dir.iterdir() if f.is_file()]

    def rebuild_from_config(self) -> None:
        """根据配置文件中的文件列表重建索引."""
        for file_name in self.config.kb_files:
            file_path = self.knowledge_dir / file_name
            if file_path.exists():
                try:
                    self.add_file(str(file_path))
                except ValueError:
                    pass
