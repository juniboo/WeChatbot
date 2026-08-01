"""聊天记录存取模块."""

import sqlite3
from datetime import datetime
from pathlib import Path


class ChatHistory:
    """管理 SQLite 中的聊天记录."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_table()

    def _create_table(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sender TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # 启用 WAL 模式，避免并发读写时出现 database is locked 错误
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.commit()

    def add(self, sender: str, content: str) -> int:
        """添加一条消息，返回自增 id."""
        cursor = self.conn.execute(
            "INSERT INTO messages (sender, content) VALUES (?, ?)",
            (sender, content)
        )
        self.conn.commit()
        return cursor.lastrowid

    def get_recent(self, n: int = 10) -> list[dict]:
        """获取最近 n 条消息，按时间升序."""
        rows = self.conn.execute(
            "SELECT sender, content, created_at FROM messages ORDER BY id DESC LIMIT ?",
            (n,)
        ).fetchall()
        return [{"sender": r["sender"], "content": r["content"], "created_at": r["created_at"]}
                for r in reversed(rows)]

    def search(self, keyword: str) -> list[dict]:
        """按关键词搜索消息."""
        rows = self.conn.execute(
            "SELECT sender, content, created_at FROM messages WHERE content LIKE ? ORDER BY id DESC",
            (f"%{keyword}%",)
        ).fetchall()
        return [{"sender": r["sender"], "content": r["content"], "created_at": r["created_at"]}
                for r in rows]

    def export(self, file_path: str) -> None:
        """导出全部聊天记录为 txt 文件."""
        rows = self.conn.execute(
            "SELECT sender, content, created_at FROM messages ORDER BY id ASC"
        ).fetchall()
        with open(file_path, "w", encoding="utf-8") as f:
            for r in rows:
                label = "👤 用户" if r["sender"] == "user" else "🤖 机器人"
                f.write(f"[{r['created_at']}] {label}: {r['content']}\n")

    def count(self) -> int:
        """返回消息总数."""
        row = self.conn.execute("SELECT COUNT(*) as cnt FROM messages").fetchone()
        return row["cnt"]

    def close(self) -> None:
        self.conn.close()
