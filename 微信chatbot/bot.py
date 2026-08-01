"""微信陪聊机器人 — 主入口.

启动方式：
    python bot.py

首次运行会自动生成 config.yaml，需要填入 DeepSeek API Key 后重新启动。
控制面板：http://localhost:7860
"""

import sys
import logging
from pathlib import Path

# ── 路径定义 ──
BASE_DIR = Path(__file__).parent
CONFIG_PATH = BASE_DIR / "config.yaml"
DB_PATH = BASE_DIR / "data" / "chat.db"
DATA_DIR = str(BASE_DIR / "data")

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(BASE_DIR / "data" / "bot.log"), encoding="utf-8"),
    ],
)
logger = logging.getLogger("bot")

from src.config import load_config, save_config, Config
from src.chat_history import ChatHistory
from src.persona import Persona
from src.ai_engine import AIEngine
from src.knowledge_base import KnowledgeBase
from src.wcf_bridge import WCFBridge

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
    if kb:
        kb.close()
    logger.info("👋 再见！")


if __name__ == "__main__":
    main()
