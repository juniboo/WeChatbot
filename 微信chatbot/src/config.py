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
