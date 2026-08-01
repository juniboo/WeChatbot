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
