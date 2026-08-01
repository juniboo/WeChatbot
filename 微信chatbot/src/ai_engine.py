"""AI 引擎模块 — 上下文组装 + DeepSeek API 调用."""

import time
import random
import logging
from openai import OpenAI
from src.config import Config
from src.persona import Persona
from src.chat_history import ChatHistory

logger = logging.getLogger(__name__)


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
        return reply[:max_length - 1] + "…"

    def generate_reply(self, user_message: str) -> str:
        """生成对用户消息的回复."""
        messages = self._build_messages(user_message)

        for attempt in range(2):  # 最多重试1次
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,
                    max_tokens=self.config.max_reply_length,
                    temperature=0.8,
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

            except Exception:
                logger.exception("AI API call failed")
                if attempt == 0:
                    time.sleep(1)  # 重试前等一秒
                    continue
                # 两次都失败，返回兜底回复
                fallback = "（我刚才走神了，再说一遍？）"
                self.history.add("user", user_message)
                self.history.add("bot", fallback)
                return fallback
