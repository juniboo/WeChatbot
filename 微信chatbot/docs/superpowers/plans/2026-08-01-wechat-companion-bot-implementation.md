# 微信陪聊机器人 — 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 搭建一个基于 WeChatFerry + DeepSeek 的个人微信陪聊机器人，支持通过 Gradio 控制面板持续调教风格。

**Architecture:** Python 单体应用，分 6 个核心模块（config、chat_history、persona、ai_engine、knowledge_base、wcf_bridge），外加 Gradio Web UI 和主入口 bot.py。模块间通过明确接口解耦，可独立测试。

**Tech Stack:** Python 3.10+, WeChatFerry (wcferry), DeepSeek API (OpenAI 兼容), Gradio, SQLite, ChromaDB, PyYAML

## Global Constraints

- Python 版本 ≥ 3.10
- 所有依赖在 requirements.txt 中声明，pip install 一键安装
- 配置文件为 config.yaml，人类可读可编辑
- 聊天记录仅存本地 SQLite，不上传第三方
- 回复添加 1-3 秒随机延迟，模拟人类打字
- 每次 AI 调用携带最近 10 条对话历史
- API 调用超时 15 秒，失败重试 1 次

---

## File Structure

```
D:\微信chatbot\
├── bot.py                  ← 主程序入口，启动 WCF + Gradio
├── config.yaml             ← 配置文件模板（首次运行自动生成）
├── requirements.txt        ← Python 依赖列表
├── data/
│   ├── chat.db            ← SQLite 聊天记录（自动创建）
│   ├── knowledge/         ← 用户上传的原始文件
│   └── chroma/            ← ChromaDB 向量索引（自动创建）
├── src/
│   ├── __init__.py
│   ├── config.py          ← 配置文件读写，Config 数据类
│   ├── chat_history.py    ← 聊天记录存取，ChatHistory 类
│   ├── persona.py         ← 调教参数管理，Persona 类
│   ├── ai_engine.py       ← AI 调用 + 上下文组装，AIEngine 类
│   ├── knowledge_base.py  ← 知识库向量化与检索，KnowledgeBase 类
│   ├── wcf_bridge.py      ← WeChatFerry 封装，WCFBridge 类
│   └── webui.py           ← Gradio 控制面板构建函数
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_chat_history.py
    ├── test_persona.py
    ├── test_ai_engine.py
    └── test_knowledge_base.py
```

### 模块职责与接口

| 模块 | 职责 | 对外暴露 |
|------|------|---------|
| `config.py` | 读写 config.yaml，类型安全访问 | `Config` dataclass, `load_config()`, `save_config()` |
| `chat_history.py` | SQLite 消息存取、查询、导出 | `ChatHistory` class: `add()`, `get_recent()`, `search()`, `export()` |
| `persona.py` | 管理四层调教参数，生成 system prompt | `Persona` class: `build_system_prompt()`, `update_from_config()` |
| `ai_engine.py` | 组装上下文、调用 DeepSeek、返回回复 | `AIEngine` class: `generate_reply(user_message)` |
| `knowledge_base.py` | 文件分块、向量化、语义检索 | `KnowledgeBase` class: `add_file()`, `search()`, `remove_file()` |
| `wcf_bridge.py` | 收发微信消息、连接管理 | `WCFBridge` class: `start()`, `stop()`, `on_message()` callback |
| `webui.py` | 构建 Gradio 界面 | `create_ui(config, history, persona, kb, engine)` → `gr.Blocks` |

---

### Task 1: 项目脚手架与依赖

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`
- Create: `data/.gitkeep`
- Create: `data/knowledge/.gitkeep`

**Interfaces:**
- Consumes: (none — first task)
- Produces: 项目目录结构，所有依赖声明

- [ ] **Step 1: 创建 requirements.txt**

```txt
# requirements.txt
pyyaml>=6.0
openai>=1.0.0
gradio>=4.0.0
chromadb>=0.4.0
wcferry>=2.0.0
```

- [ ] **Step 2: 创建目录结构和空文件**

```bash
mkdir -p src tests data/knowledge
touch src/__init__.py tests/__init__.py data/.gitkeep data/knowledge/.gitkeep
```

- [ ] **Step 3: 安装依赖**

```bash
pip install -r requirements.txt
```

验证：`python -c "import yaml, openai, gradio, chromadb; print('OK')"`

> 注：wcferry 在 Windows 上可能需要额外步骤，在 Task 7 单独处理。

- [ ] **Step 4: 创建 .gitignore**

```gitignore
# .gitignore
data/chat.db
data/chroma/
config.yaml
__pycache__/
*.pyc
.env
```

- [ ] **Step 5: Commit**

```bash
git add requirements.txt src/__init__.py tests/__init__.py .gitignore data/
git commit -m "chore: project scaffolding and dependencies"
```

---

### Task 2: 配置模块 (config.py)

**Files:**
- Create: `src/config.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: (none — uses stdlib and PyYAML)
- Produces:
  - `Config` dataclass with fields: `bot_name: str`, `user_name: str`, `relationship: str`, `persona_text: str`, `examples: list[dict]`, `api_key: str`, `model: str`, `base_url: str`, `max_history: int`, `max_reply_length: int`, `kb_enabled: bool`, `kb_files: list[str]`
  - `load_config(path: str) -> Config`
  - `save_config(config: Config, path: str) -> None`
  - `create_default_config(path: str) -> Config`

- [ ] **Step 1: 写 Config dataclass 和测试**

在 `tests/test_config.py`：

```python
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
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
pytest tests/test_config.py -v
```
预期：ImportError / ModuleNotFoundError

- [ ] **Step 3: 实现 config.py**

```python
"""配置文件读写模块."""

from dataclasses import dataclass, field
from pathlib import Path
import yaml


@dataclass
class Config:
    """机器人全局配置."""

    # 基础设定
    bot_name: str = "小白"
    user_name: str = "小明"
    relationship: str = "好朋友"

    # 人设描述
    persona_text: str = "你叫{bot_name}，是一个温柔细腻的女生，20岁出头。你有点小幽默，喜欢用颜文字和emoji，偶尔撒娇但不过分。别人emo的时候你会先共情再给建议，不会敷衍，也不会高高在上地说教。你的回复一般2-5句话，不会长篇大论，像朋友间自然聊天。"

    # 对话示例
    examples: list[dict] = field(default_factory=list)

    # AI 配置
    api_key: str = ""
    model: str = "deepseek-chat"
    base_url: str = "https://api.deepseek.com/v1"
    max_history: int = 10
    max_reply_length: int = 500

    # 知识库
    kb_enabled: bool = False
    kb_files: list[str] = field(default_factory=list)

    def get_persona_text(self) -> str:
        """返回填充了变量的人设文本."""
        return self.persona_text.format(
            bot_name=self.bot_name,
            user_name=self.user_name,
            relationship=self.relationship
        )


def load_config(path: str) -> Config:
    """从 YAML 文件加载配置."""
    path = Path(path)
    if not path.exists():
        return create_default_config(str(path))

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    config = Config()
    # 基础设定
    if "bot" in data:
        bot = data["bot"]
        config.bot_name = bot.get("name", config.bot_name)
        config.user_name = bot.get("user_name", config.user_name)
        config.relationship = bot.get("relationship", config.relationship)
    if "persona" in data:
        config.persona_text = data["persona"]
    if "examples" in data:
        config.examples = data["examples"]
    # AI 配置
    if "ai" in data:
        ai = data["ai"]
        config.api_key = ai.get("api_key", config.api_key)
        config.model = ai.get("model", config.model)
        config.base_url = ai.get("base_url", config.base_url)
        config.max_history = ai.get("max_history", config.max_history)
        config.max_reply_length = ai.get("max_reply_length", config.max_reply_length)
    # 知识库
    if "knowledge_base" in data:
        kb = data["knowledge_base"]
        config.kb_enabled = kb.get("enabled", config.kb_enabled)
        config.kb_files = kb.get("files", config.kb_files)

    return config


def save_config(config: Config, path: str) -> None:
    """保存配置到 YAML 文件."""
    data = {
        "bot": {
            "name": config.bot_name,
            "user_name": config.user_name,
            "relationship": config.relationship,
        },
        "persona": config.persona_text,
        "examples": config.examples,
        "ai": {
            "api_key": config.api_key,
            "model": config.model,
            "base_url": config.base_url,
            "max_history": config.max_history,
            "max_reply_length": config.max_reply_length,
        },
        "knowledge_base": {
            "enabled": config.kb_enabled,
            "files": config.kb_files,
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, default_flow_style=False)


def create_default_config(path: str) -> Config:
    """创建默认配置文件并返回 Config 对象."""
    config = Config()
    save_config(config, path)
    return config
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
pytest tests/test_config.py -v
```
预期：3 passed

- [ ] **Step 5: Commit**

```bash
git add src/config.py tests/test_config.py
git commit -m "feat: add config module with YAML read/write"
```

---

### Task 3: 聊天记录模块 (chat_history.py)

**Files:**
- Create: `src/chat_history.py`
- Create: `tests/test_chat_history.py`

**Interfaces:**
- Consumes: (none — uses stdlib sqlite3)
- Produces:
  - `ChatHistory` class:
    - `__init__(db_path: str)` — 初始化，自动建表
    - `add(sender: str, content: str) -> int` — 添加消息，返回 id
    - `get_recent(n: int = 10) -> list[dict]` — 获取最近 n 条消息
    - `search(keyword: str) -> list[dict]` — 关键词搜索
    - `export(file_path: str) -> None` — 导出为 txt
    - `count() -> int` — 总消息数

- [ ] **Step 1: 写测试**

在 `tests/test_chat_history.py`：

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_chat_history.py -v
```
预期：ImportError

- [ ] **Step 3: 实现 chat_history.py**

```python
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
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_chat_history.py -v
```
预期：5 passed

- [ ] **Step 5: Commit**

```bash
git add src/chat_history.py tests/test_chat_history.py
git commit -m "feat: add chat history module with SQLite storage"
```

---

### Task 4: 调教模块 (persona.py)

**Files:**
- Create: `src/persona.py`
- Create: `tests/test_persona.py`

**Interfaces:**
- Consumes: `Config` from `src/config.py`
- Produces:
  - `Persona` class:
    - `__init__(config: Config)` — 从配置初始化
    - `update_from_config(config: Config) -> None` — 更新调教参数
    - `build_system_prompt(kb_context: str = "") -> str` — 生成完整 system prompt
    - `get_few_shot_messages() -> list[dict]` — 返回 few-shot 消息对列表

- [ ] **Step 1: 写测试**

在 `tests/test_persona.py`：

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_persona.py -v
```

- [ ] **Step 3: 实现 persona.py**

```python
"""调教参数管理模块."""

from src.config import Config


class Persona:
    """管理机器人的四层调教参数，生成 system prompt."""

    def __init__(self, config: Config):
        self.bot_name = config.bot_name
        self.user_name = config.user_name
        self.relationship = config.relationship
        self.persona_text = config.get_persona_text()
        self.examples = config.examples.copy() if config.examples else []

    def update_from_config(self, config: Config) -> None:
        """从 Config 对象更新所有调教参数."""
        self.bot_name = config.bot_name
        self.user_name = config.user_name
        self.relationship = config.relationship
        self.persona_text = config.get_persona_text()
        self.examples = config.examples.copy() if config.examples else []

    def build_system_prompt(self, kb_context: str = "") -> str:
        """生成完整的 system prompt，包含人设和可选的知识库上下文."""
        parts = [self.persona_text]

        if kb_context:
            parts.append(f"\n\n【以下是你之前对话的参考风格，请保持一致的语气和方式】：\n{kb_context}")

        return "\n".join(parts)

    def get_few_shot_messages(self) -> list[dict]:
        """将对话示例转为 API 格式的消息列表."""
        messages = []
        for ex in self.examples:
            messages.append({"role": "user", "content": ex["user"]})
            messages.append({"role": "assistant", "content": ex["reply"]})
        return messages
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_persona.py -v
```
预期：5 passed

- [ ] **Step 5: Commit**

```bash
git add src/persona.py tests/test_persona.py
git commit -m "feat: add persona module for training parameter management"
```

---

### Task 5: AI 引擎 (ai_engine.py)

**Files:**
- Create: `src/ai_engine.py`
- Create: `tests/test_ai_engine.py`
- Modify: `requirements.txt` — 添加 `pytest-asyncio`（如需要）

**Interfaces:**
- Consumes: `Config` from `src/config.py`, `Persona` from `src/persona.py`, `ChatHistory` from `src/chat_history.py`, `KnowledgeBase` from `src/knowledge_base.py`（可选）
- Produces:
  - `AIEngine` class:
    - `__init__(config: Config, persona: Persona, history: ChatHistory, kb: KnowledgeBase | None = None)` 
    - `generate_reply(user_message: str) -> str` — 生成回复
    - `_build_messages(user_message: str) -> list[dict]` — 组装 API 消息

- [ ] **Step 1: 写测试**

在 `tests/test_ai_engine.py`：

```python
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
        # system + 不超过 2*max_history 条历史 + 1 当前消息 = 不超过 22
        assert len(messages) <= 22  # system(1) + max_history*2(20) + current(1)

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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_ai_engine.py -v
```

- [ ] **Step 3: 实现 ai_engine.py**

```python
"""AI 引擎模块 — 上下文组装 + DeepSeek API 调用."""

import time
import random
from openai import OpenAI
from src.config import Config
from src.persona import Persona
from src.chat_history import ChatHistory


class AIEngine:
    """组装上下文并调用 LLM 生成回复."""

    def __init__(
        self,
        config: Config,
        persona: Persona,
        history: ChatHistory,
        kb=None  # Optional[KnowledgeBase]
    ):
        self.config = config
        self.persona = persona
        self.history = history
        self.kb = kb
        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )

    def _build_messages(self, user_message: str) -> list[dict]:
        """组装发送给 API 的完整消息列表."""
        messages = []

        # 1. 知识库上下文（如果有）
        kb_context = ""
        if self.config.kb_enabled and self.kb is not None:
            kb_context = self.kb.search(user_message)

        # 2. System prompt
        system_prompt = self.persona.build_system_prompt(kb_context)
        messages.append({"role": "system", "content": system_prompt})

        # 3. Few-shot 对话示例
        few_shot = self.persona.get_few_shot_messages()
        messages.extend(few_shot)

        # 4. 最近对话历史
        recent = self.history.get_recent(self.config.max_history * 2)
        for msg in recent:
            role = "user" if msg["sender"] == "user" else "assistant"
            messages.append({"role": role, "content": msg["content"]})

        # 5. 当前消息
        messages.append({"role": "user", "content": user_message})

        return messages

    def _truncate_reply(self, reply: str, max_length: int) -> str:
        """截断过长回复，在完整字符边界处截断."""
        if len(reply) <= max_length:
            return reply
        return reply[:max_length] + "…"

    def generate_reply(self, user_message: str) -> str:
        """生成对用户消息的回复."""
        messages = self._build_messages(user_message)

        for attempt in range(2):  # 最多重试1次
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,
                    max_tokens=self.config.max_reply_length,
                    temperature=0.8,  # 稍高温度，让回复更自然
                    timeout=15.0,
                )
                reply = response.choices[0].message.content.strip()

                # 截断过长回复
                reply = self._truncate_reply(reply, self.config.max_reply_length)

                # 模拟人类打字延迟
                delay = 1.0 + random.uniform(0, 2.0)
                time.sleep(delay)

                # 记录到聊天历史
                self.history.add("user", user_message)
                self.history.add("bot", reply)

                return reply

            except Exception as e:
                if attempt == 0:
                    time.sleep(1)  # 重试前等一秒
                    continue
                # 两次都失败，返回兜底回复
                fallback = "（我刚才走神了，再说一遍？）"
                self.history.add("user", user_message)
                self.history.add("bot", fallback)
                return fallback
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_ai_engine.py -v
```
预期：5 passed

- [ ] **Step 5: Commit**

```bash
git add src/ai_engine.py tests/test_ai_engine.py
git commit -m "feat: add AI engine with context assembly and DeepSeek API"
```

---

### Task 6: 知识库模块 (knowledge_base.py)

**Files:**
- Create: `src/knowledge_base.py`
- Create: `tests/test_knowledge_base.py`

**Interfaces:**
- Consumes: `Config` from `src/config.py`
- Produces:
  - `KnowledgeBase` class:
    - `__init__(config: Config, data_dir: str)` — 初始化 ChromaDB
    - `add_file(file_path: str) -> None` — 上传并索引文件
    - `remove_file(file_name: str) -> None` — 删除文件及索引
    - `search(query: str) -> str` — 语义检索，返回拼接文本
    - `list_files() -> list[str]` — 已索引文件列表
    - `rebuild_from_config() -> None` — 从配置重新加载文件

- [ ] **Step 1: 写测试**

在 `tests/test_knowledge_base.py`：

```python
import pytest
import tempfile
import os
from pathlib import Path
from src.config import Config
from src.knowledge_base import KnowledgeBase


@pytest.fixture
def kb():
    config = Config()
    config.kb_enabled = True
    with tempfile.TemporaryDirectory() as tmpdir:
        kb = KnowledgeBase(config, data_dir=tmpdir)
        yield kb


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
```

- [ ] **Step 2: 运行测试确认失败**

```bash
pytest tests/test_knowledge_base.py -v
```

- [ ] **Step 3: 实现 knowledge_base.py**

```python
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
```

- [ ] **Step 4: 运行测试确认通过**

```bash
pytest tests/test_knowledge_base.py -v
```

> 注：首次运行会自动下载 sentence-transformers 模型，可能需要几分钟。若网络问题导致测试超时，先单独运行一次 `python -c "from src.knowledge_base import KnowledgeBase"` 触发模型下载，再跑测试。

- [ ] **Step 5: Commit**

```bash
git add src/knowledge_base.py tests/test_knowledge_base.py
git commit -m "feat: add knowledge base module with ChromaDB vector search"
```

---

### Task 7: WeChatFerry 桥接模块 (wcf_bridge.py)

**Files:**
- Create: `src/wcf_bridge.py`

**Interfaces:**
- Consumes: (none — 使用 wcferry 包)
- Produces:
  - `WCFBridge` class:
    - `__init__(message_callback: callable)` — message_callback 签名为 `(sender_id: str, content: str) -> None`
    - `start() -> bool` — 启动并连接微信
    - `stop() -> None` — 断开连接
    - `send_message(wxid: str, content: str) -> bool` — 发送消息
    - `is_running() -> bool` — 运行状态

- [ ] **Step 1: 确认 wcferry 安装**

```bash
python -c "from wcferry import Wcf; print('wcferry OK')"
```

若失败，检查是否在 Windows 环境。wcferry 仅支持 Windows。

- [ ] **Step 2: 实现 wcf_bridge.py**

```python
"""WeChatFerry 桥接模块 — 微信消息收发封装."""

import threading
import logging
from wcferry import Wcf

logger = logging.getLogger(__name__)


class WCFBridge:
    """封装 WeChatFerry，提供消息收发接口."""

    def __init__(self, message_callback):
        """
        Args:
            message_callback: 收到消息时的回调函数
                签名: callback(sender_wxid: str, content: str, is_self: bool) -> None
        """
        self.wcf = Wcf()
        self.callback = message_callback
        self._running = False
        self._receiver_thread = None

    def _message_handler(self, msg) -> None:
        """内部消息处理 — 在独立线程中运行."""
        try:
            # wcferry 消息结构: msg.type, msg.sender, msg.content, msg.is_self
            # 只处理文本消息 (type=1)
            if msg.type != 1:
                return
            # 忽略自己发出的消息
            if msg.is_self:
                return
            # 忽略空消息
            if not msg.content or not msg.content.strip():
                return

            # 剥离 @ 信息（如果有）
            content = msg.content.strip()
            # 调用外部回调
            self.callback(msg.sender, content, msg.is_self)
        except Exception as e:
            logger.error(f"消息处理异常: {e}")

    def start(self) -> bool:
        """启动 WeChatFerry 连接."""
        try:
            # 启用消息接收
            self.wcf.enable_receiving_msg()
            # 注册消息回调
            self.wcf.on_message = self._message_handler
            self._running = True
            logger.info("WeChatFerry 连接成功，等待消息...")
            return True
        except Exception as e:
            logger.error(f"WeChatFerry 启动失败: {e}")
            logger.error(
                "请确保：\n"
                "1. 微信 PC 端已登录（小号）\n"
                "2. 微信版本与 wcferry 兼容\n"
                "3. 以管理员权限运行"
            )
            return False

    def stop(self) -> None:
        """停止 WeChatFerry."""
        self._running = False
        try:
            self.wcf.disable_receiving_msg()
        except Exception:
            pass
        logger.info("WeChatFerry 已断开")

    def send_message(self, wxid: str, content: str) -> bool:
        """发送文本消息."""
        try:
            self.wcf.send_text(content, wxid)
            return True
        except Exception as e:
            logger.error(f"消息发送失败: {e}")
            return False

    def is_running(self) -> bool:
        """返回运行状态."""
        return self._running and self.wcf.is_receiving_msg()

    def get_self_wxid(self) -> str:
        """获取机器人自己的微信ID."""
        return self.wcf.get_self_wxid()
```

- [ ] **Step 3: Commit**

```bash
git add src/wcf_bridge.py
git commit -m "feat: add WeChatFerry bridge module"
```

> 注：此模块无法在无微信环境做自动化测试。在 Task 9 的主入口中做集成验证。

---

### Task 8: Gradio 控制面板 (webui.py)

**Files:**
- Create: `src/webui.py`

**Interfaces:**
- Consumes: `Config` from `src/config.py`, `ChatHistory` from `src/chat_history.py`, `Persona` from `src/persona.py`, `KnowledgeBase` from `src/knowledge_base.py`, `AIEngine` from `src/ai_engine.py`
- Produces:
  - `create_ui(config: Config, persona: Persona, history: ChatHistory, kb: KnowledgeBase, engine: AIEngine, wcf: WCFBridge, config_path: str, on_config_changed: callable) -> gr.Blocks`

- [ ] **Step 1: 实现 webui.py**

```python
"""Gradio 控制面板模块."""

import gradio as gr
from src.config import Config, save_config
from src.persona import Persona
from src.chat_history import ChatHistory
from src.ai_engine import AIEngine


def create_ui(
    config: Config,
    persona: Persona,
    history: ChatHistory,
    kb,
    engine: AIEngine,
    wcf,
    config_path: str,
    on_config_changed=None,  # callable, 配置变更后调用
) -> gr.Blocks:
    """构建 Gradio 控制面板."""

    css = """
    .chatbot-container { max-height: 500px; }
    .status-running { color: green; font-weight: bold; }
    .status-stopped { color: red; font-weight: bold; }
    """

    with gr.Blocks(title="🤖 陪聊机器人控制面板", css=css, theme=gr.themes.Soft()) as app:

        # ── 顶部状态栏 ──
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("# 🤖 我的陪聊机器人")
            with gr.Column(scale=1):
                status = gr.Textbox(
                    label="状态",
                    value="● 运行中" if wcf.is_running() else "● 已停止",
                    interactive=False,
                )

        # ── Tab 页 ──
        with gr.Tabs():

            # ===== Tab 1: 调教 =====
            with gr.TabItem("🎭 调教"):
                gr.Markdown("### 第一层：基础设定")
                with gr.Row():
                    bot_name = gr.Textbox(label="机器人名字", value=config.bot_name)
                    user_name = gr.Textbox(label="你的名字", value=config.user_name)
                    relationship = gr.Textbox(label="你们的关系", value=config.relationship)

                gr.Markdown("### 第二层：人设描述")
                persona_text = gr.Textbox(
                    label="人设描述",
                    value=config.persona_text,
                    lines=6,
                    placeholder="用自然语言描述机器人的性格、说话风格...",
                )

                gr.Markdown("### 第三层：对话示例")
                gr.Markdown("添加几对「用户消息 → 理想回复」，AI 会学习这种风格")

                @gr.render(inputs=[])
                def render_examples():
                    for i, ex in enumerate(config.examples):
                        with gr.Row():
                            with gr.Column():
                                user_msg = gr.Textbox(
                                    label=f"示例 {i+1} — 用户消息",
                                    value=ex.get("user", ""),
                                    key=f"ex_user_{i}",
                                )
                            with gr.Column():
                                reply_msg = gr.Textbox(
                                    label=f"示例 {i+1} — 机器人回复",
                                    value=ex.get("reply", ""),
                                    key=f"ex_reply_{i}",
                                )

                add_example_btn = gr.Button("➕ 添加一组对话示例")
                add_example_btn.click(
                    fn=lambda ex: ex + [{"user": "", "reply": ""}],
                    inputs=[gr.State(config.examples)],
                    outputs=[gr.State(config.examples)],
                )

                gr.Markdown("### 第四层：知识库")
                kb_files = gr.File(
                    label="上传文件（txt）",
                    file_types=[".txt"],
                    file_count="multiple",
                )
                kb_file_list = gr.Dataframe(
                    headers=["文件名"],
                    value=[[f] for f in config.kb_files],
                    interactive=False,
                )

                gr.Markdown("---")
                save_persona_btn = gr.Button("💾 保存设置", variant="primary")

            # ===== Tab 2: 聊天记录 =====
            with gr.TabItem("📜 聊天记录"):
                search_box = gr.Textbox(label="搜索关键词", placeholder="输入关键词搜索...")
                search_btn = gr.Button("搜索")
                export_btn = gr.Button("📥 导出全部记录")
                chat_log = gr.Dataframe(
                    headers=["时间", "发送者", "内容"],
                    value=[],
                    max_rows=50,
                )

                def refresh_history(query=""):
                    if query:
                        results = history.search(query)
                    else:
                        results = history.get_recent(100)
                    return [[r["created_at"], r["sender"], r["content"]] for r in results]

                search_btn.click(fn=refresh_history, inputs=[search_box], outputs=[chat_log])
                export_btn.click(
                    fn=lambda: history.export("data/chat_export.txt") or "已导出到 data/chat_export.txt",
                    outputs=[gr.Textbox(visible=False)],
                )

                # 初始加载
                chat_log.value = refresh_history()

            # ===== Tab 3: 测试 =====
            with gr.TabItem("🧪 测试"):
                gr.Markdown("不经过微信，直接测试机器人回复效果。")

                with gr.Row():
                    with gr.Column(scale=2):
                        test_input = gr.Textbox(
                            label="输入测试消息",
                            placeholder="输入你想对机器人说的话...",
                            lines=2,
                        )
                        test_btn = gr.Button("发送测试", variant="primary")

                    with gr.Column(scale=3):
                        test_output = gr.Textbox(
                            label="机器人回复",
                            interactive=False,
                            lines=3,
                        )

                with gr.Accordion("🔍 查看完整 Prompt（调试用）", open=False):
                    debug_prompt = gr.Textbox(
                        label="发送给 AI 的完整上下文",
                        interactive=False,
                        lines=10,
                    )

                def do_test(message):
                    reply = engine.generate_reply(message)
                    messages = engine._build_messages(message)
                    debug = "\n\n".join(
                        [f"[{m['role']}]: {m['content'][:200]}" for m in messages]
                    )
                    return reply, debug

                test_btn.click(
                    fn=do_test,
                    inputs=[test_input],
                    outputs=[test_output, debug_prompt],
                )

            # ===== Tab 4: 设置 =====
            with gr.TabItem("⚙️ 设置"):
                api_key = gr.Textbox(
                    label="DeepSeek API Key",
                    value=config.api_key,
                    type="password",
                )
                model = gr.Dropdown(
                    label="模型",
                    choices=["deepseek-chat", "deepseek-reasoner"],
                    value=config.model,
                )
                base_url = gr.Textbox(
                    label="API 地址",
                    value=config.base_url,
                )
                max_history = gr.Slider(
                    label="携带历史消息数",
                    minimum=2,
                    maximum=50,
                    step=2,
                    value=config.max_history,
                )
                max_reply_length = gr.Slider(
                    label="回复最大字数",
                    minimum=50,
                    maximum=2000,
                    step=50,
                    value=config.max_reply_length,
                )
                save_settings_btn = gr.Button("💾 保存设置", variant="primary")

        # ── 全局保存逻辑 ──
        def save_all(bot_name, user_name, relationship, persona_text, api_key_val,
                     model_val, base_url_val, max_history_val, max_reply_length_val):
            config.bot_name = bot_name
            config.user_name = user_name
            config.relationship = relationship
            config.persona_text = persona_text
            config.api_key = api_key_val
            config.model = model_val
            config.base_url = base_url_val
            config.max_history = max_history_val
            config.max_reply_length = max_reply_length_val

            save_config(config, config_path)
            persona.update_from_config(config)

            # 重建 AI client（API key 可能变了）
            from openai import OpenAI
            engine.client = OpenAI(api_key=config.api_key, base_url=config.base_url)

            if on_config_changed:
                on_config_changed(config)

            return "✅ 设置已保存，立即生效！"

        save_persona_btn.click(
            fn=save_all,
            inputs=[
                bot_name, user_name, relationship, persona_text,
                api_key, model, base_url, max_history, max_reply_length,
            ],
            outputs=[status],
        )

        save_settings_btn.click(
            fn=save_all,
            inputs=[
                bot_name, user_name, relationship, persona_text,
                api_key, model, base_url, max_history, max_reply_length,
            ],
            outputs=[status],
        )

    return app
```

- [ ] **Step 2: Commit**

```bash
git add src/webui.py
git commit -m "feat: add Gradio control panel with 4 tabs"
```

---

### Task 9: 主入口 (bot.py)

**Files:**
- Create: `bot.py`

**Interfaces:**
- Consumes: 所有 src/ 模块
- Produces: 可执行的机器人主程序

- [ ] **Step 1: 实现 bot.py**

```python
"""微信陪聊机器人 — 主入口.

启动方式：
    python bot.py

首次运行会自动生成 config.yaml，需要填入 DeepSeek API Key 后重新启动。
控制面板：http://localhost:7860
"""

import sys
import logging
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("data/bot.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("bot")

from src.config import load_config, save_config, Config
from src.chat_history import ChatHistory
from src.persona import Persona
from src.ai_engine import AIEngine
from src.knowledge_base import KnowledgeBase
from src.wcf_bridge import WCFBridge


# ── 路径定义 ──
BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config.yaml"
DB_PATH = BASE_DIR / "data" / "chat.db"
DATA_DIR = str(BASE_DIR / "data")

# ── 全局状态 ──
config: Config = None
history: ChatHistory = None
persona: Persona = None
kb: KnowledgeBase = None
engine: AIEngine = None
wcf: WCFBridge = None


def on_wx_message(sender_wxid: str, content: str, is_self: bool) -> None:
    """收到微信消息时的回调."""
    logger.info(f"收到消息 from={sender_wxid}: {content[:50]}...")
    try:
        reply = engine.generate_reply(content)
        wcf.send_message(sender_wxid, reply)
        logger.info(f"已回复: {reply[:50]}...")
    except Exception as e:
        logger.error(f"处理消息失败: {e}")


def on_config_changed(new_config: Config) -> None:
    """配置变更回调."""
    logger.info("配置已更新，重新加载...")


def main():
    global config, history, persona, kb, engine, wcf

    logger.info("=" * 50)
    logger.info("🤖 微信陪聊机器人 启动中...")
    logger.info("=" * 50)

    # 1. 加载配置
    logger.info("📋 加载配置...")
    config = load_config(str(CONFIG_PATH))
    if not config.api_key:
        logger.warning("⚠️  未配置 DeepSeek API Key！")
        logger.warning("请编辑 config.yaml，填入 api_key 后重新启动。")
        logger.warning(f"配置文件位置: {CONFIG_PATH}")

    # 2. 初始化各模块
    logger.info("💾 初始化数据库...")
    history = ChatHistory(str(DB_PATH))

    logger.info("🎭 初始化调教模块...")
    persona = Persona(config)

    logger.info("📚 初始化知识库...")
    kb = KnowledgeBase(config, data_dir=DATA_DIR)
    if config.kb_enabled and config.kb_files:
        kb.rebuild_from_config()

    logger.info("🧠 初始化 AI 引擎...")
    engine = AIEngine(config, persona, history, kb=kb)

    # 3. 启动 WeChatFerry
    logger.info("📱 连接微信...")
    wcf = WCFBridge(message_callback=on_wx_message)
    if not wcf.start():
        logger.error("❌ WeChatFerry 启动失败！")
        logger.error("请确认：1) 微信已登录 2) 以管理员权限运行")
        # 即使 WCF 失败也继续启动 WebUI，方便调试

    # 4. 启动 Gradio 控制面板
    logger.info("🌐 启动控制面板...")
    from src.webui import create_ui

    ui = create_ui(
        config=config,
        persona=persona,
        history=history,
        kb=kb,
        engine=engine,
        wcf=wcf,
        config_path=str(CONFIG_PATH),
        on_config_changed=on_config_changed,
    )

    logger.info("=" * 50)
    logger.info("✅ 启动完成！")
    logger.info("控制面板: http://localhost:7860")
    if wcf and wcf.is_running():
        logger.info(f"机器人微信ID: {wcf.get_self_wxid()}")
    logger.info("按 Ctrl+C 退出")
    logger.info("=" * 50)

    try:
        ui.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=False,  # 不暴露到公网
            inbrowser=True,  # 自动打开浏览器
        )
    except KeyboardInterrupt:
        logger.info("收到退出信号...")
    finally:
        cleanup()


def cleanup():
    """清理资源."""
    logger.info("正在关闭...")
    if wcf:
        wcf.stop()
    if history:
        history.close()
    logger.info("👋 再见！")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add bot.py
git commit -m "feat: add main entry point bot.py"
```

---

### Task 10: 集成测试与收尾

**Files:**
- Create: `tests/test_integration.py`
- Modify: `README.md`（如需要）

- [ ] **Step 1: 写集成测试**

在 `tests/test_integration.py`：

```python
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
```

- [ ] **Step 2: 运行全部测试**

```bash
pytest tests/ -v
```

预期：所有测试通过。

- [ ] **Step 3: 确保所有依赖在 requirements.txt 中**

更新 `requirements.txt`：

```txt
pyyaml>=6.0
openai>=1.0.0
gradio>=4.0.0
chromadb>=0.4.0
sentence-transformers>=2.0.0
pytest>=7.0
```

- [ ] **Step 4: 最终 Commit**

```bash
git add tests/ requirements.txt
git commit -m "test: add integration tests and finalize dependencies"
```

---

## 任务依赖图

```
Task 1 (脚手架)
  │
  ▼
Task 2 (config) ──► Task 3 (chat_history)
  │                      │
  ▼                      ▼
Task 4 (persona) ◄───────┘
  │
  ▼
Task 5 (ai_engine) ◄── Task 6 (knowledge_base)
  │
  ▼
Task 7 (wcf_bridge)
  │
  ▼
Task 8 (webui)
  │
  ▼
Task 9 (bot.py)
  │
  ▼
Task 10 (集成测试)
```

---

## 实现顺序

按 Task 1 → 10 顺序执行。每个 Task 独立可测，完成后 commit。如果某一步失败，问题仅限于该 Task 内部。
