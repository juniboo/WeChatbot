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
