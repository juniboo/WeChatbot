"""Gradio 控制面板模块."""

import gradio as gr
from openai import OpenAI
from src.config import Config, save_config
from src.persona import Persona
from src.chat_history import ChatHistory
from src.ai_engine import AIEngine


def _update_example(exs, idx, key, val):
    """更新示例列表中某个索引的某个字段."""
    exs = [dict(e) for e in exs]
    if idx < len(exs):
        exs[idx][key] = val
    return exs


# ---------------------------------------------------------------------------
# 可在 @gr.render 外部调用的回退刷新函数，避免闭包内引用未定义名称
# ---------------------------------------------------------------------------
def _refresh_history(history, query=""):
    """从 ChatHistory 获取数据，统一返回 Dataframe 行."""
    if query:
        results = history.search(query)
    else:
        results = history.get_recent(100)
    return [[r["created_at"], r["sender"], r["content"]] for r in results]


def _do_export(history):
    """导出聊天记录到文件."""
    path = "data/chat_export.txt"
    history.export(path)
    gr.Info(f"已导出到 {path}")
    return f"已导出到 {path}"


def create_ui(
    config: Config,
    persona: Persona,
    history: ChatHistory,
    kb,  # KnowledgeBase | None
    engine: AIEngine,
    wcf,  # WCFBridge | None
    config_path: str,
    on_config_changed=None,  # callable | None, 配置变更后调用
) -> gr.Blocks:
    """构建 Gradio 控制面板.

    Returns:
        gr.Blocks 实例，由调用方通过 app.launch() 启动.
    """

    # ---- CSS ----
    css = """
    .chatbot-container { max-height: 500px; }
    .status-running { color: green; font-weight: bold; }
    .status-stopped { color: red; font-weight: bold; }
    """

    # ---- 初始状态值 ----
    initial_status = "● 已停止"
    if wcf is not None:
        initial_status = "● 运行中" if wcf.is_running() else "● 已停止"

    initial_examples = config.examples.copy() if config.examples else []

    # ---- 构建 Blocks ----
    with gr.Blocks(title="陪聊机器人控制面板") as app:
        app.theme = gr.themes.Soft()
        app.css = css

        # ================================================================
        # 顶部状态栏
        # ================================================================
        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("# 我的陪聊机器人")
            with gr.Column(scale=1):
                status = gr.Textbox(
                    label="状态",
                    value=initial_status,
                    interactive=False,
                )

        # ---- 需要在多个事件处理中共用的 State ----
        examples_state = gr.State(initial_examples)
        render_key = gr.State(0)  # 递增触发 @gr.render 重绘

        # ================================================================
        # 4 个 Tab 页
        # ================================================================
        with gr.Tabs():

            # ===================== Tab 1: 调教 =====================
            with gr.TabItem("🎭 调教"):
                gr.Markdown("### 第一层：基础设定")
                with gr.Row():
                    bot_name = gr.Textbox(
                        label="机器人名字", value=config.bot_name
                    )
                    user_name = gr.Textbox(
                        label="你的名字", value=config.user_name
                    )
                    relationship = gr.Textbox(
                        label="你们的关系", value=config.relationship
                    )

                gr.Markdown("### 第二层：人设描述")
                persona_text = gr.Textbox(
                    label="人设描述",
                    value=config.persona_text,
                    lines=6,
                    placeholder="用自然语言描述机器人的性格、说话风格...",
                )

                # --- 第三层：对话示例 (@gr.render) ---
                gr.Markdown("### 第三层：对话示例")
                gr.Markdown(
                    "添加几对「用户消息 → 理想回复」，AI 会学习这种风格"
                )

                @gr.render(inputs=[render_key])
                def render_examples(_key):
                    ex_list = (
                        examples_state.value
                        if examples_state.value
                        else []
                    )
                    for i, ex in enumerate(ex_list):
                        with gr.Row():
                            user_msg = gr.Textbox(
                                label=f"示例 {i+1} — 用户消息",
                                value=ex.get("user", ""),
                            )
                            reply_msg = gr.Textbox(
                                label=f"示例 {i+1} — 机器人回复",
                                value=ex.get("reply", ""),
                            )
                            del_btn = gr.Button("🗑️", scale=0)

                        # 编辑时静默更新 state（不触发重绘）
                        user_msg.change(
                            fn=lambda val, exs, idx=i: _update_example(
                                exs, idx, "user", val
                            ),
                            inputs=[user_msg, examples_state],
                            outputs=[examples_state],
                        )
                        reply_msg.change(
                            fn=lambda val, exs, idx=i: _update_example(
                                exs, idx, "reply", val
                            ),
                            inputs=[reply_msg, examples_state],
                            outputs=[examples_state],
                        )
                        del_btn.click(
                            fn=lambda exs, key, idx=i: (
                                [e for j, e in enumerate(exs) if j != idx],
                                key + 1,
                            ),
                            inputs=[examples_state, render_key],
                            outputs=[examples_state, render_key],
                        )

                add_example_btn = gr.Button("➕ 添加一组对话示例")
                add_example_btn.click(
                    fn=lambda exs, key: (
                        exs + [{"user": "", "reply": ""}],
                        key + 1,
                    ),
                    inputs=[examples_state, render_key],
                    outputs=[examples_state, render_key],
                )

                # --- 第四层：知识库 ---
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

                def handle_kb_upload(files, current_list):
                    if kb is None or files is None:
                        return current_list
                    for f in files:
                        try:
                            kb.add_file(f)  # Gradio 6.x: File returns str path
                        except Exception:
                            pass
                    return [[fn] for fn in kb.list_files()]

                kb_files.upload(
                    fn=handle_kb_upload,
                    inputs=[kb_files, kb_file_list],
                    outputs=[kb_file_list],
                )

                def handle_kb_clear(current_list):
                    if kb is None:
                        return []
                    for row in (current_list or []):
                        fname = row[0] if isinstance(row, list) else row
                        try:
                            kb.remove_file(fname)
                        except Exception:
                            pass
                    return []

                kb_clear_btn = gr.Button(
                    "🗑️ 清空知识库", variant="secondary"
                )
                kb_clear_btn.click(
                    fn=handle_kb_clear,
                    inputs=[kb_file_list],
                    outputs=[kb_file_list],
                )

                gr.Markdown("---")
                save_persona_btn = gr.Button(
                    "💾 保存设置", variant="primary"
                )

            # ===================== Tab 2: 聊天记录 =====================
            with gr.TabItem("📜 聊天记录"):
                search_box = gr.Textbox(
                    label="搜索关键词", placeholder="输入关键词搜索..."
                )
                with gr.Row():
                    search_btn = gr.Button("🔍 搜索")
                    refresh_btn = gr.Button("🔄 刷新")
                    export_btn = gr.Button("📥 导出全部记录")

                chat_log = gr.Dataframe(
                    headers=["时间", "发送者", "内容"],
                    value=_refresh_history(history),
                )

                # 占位输出（事件处理器需要输出绑定，即使不显示）
                export_status = gr.Textbox(visible=False)

                search_btn.click(
                    fn=lambda q: _refresh_history(history, q),
                    inputs=[search_box],
                    outputs=[chat_log],
                )
                refresh_btn.click(
                    fn=lambda: _refresh_history(history),
                    outputs=[chat_log],
                )
                export_btn.click(
                    fn=lambda: _do_export(history),
                    outputs=[export_status],
                )

            # ===================== Tab 3: 测试 =====================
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

                with gr.Accordion(
                    "🔍 查看完整 Prompt（调试用）", open=False
                ):
                    debug_prompt = gr.Textbox(
                        label="发送给 AI 的完整上下文",
                        interactive=False,
                        lines=10,
                    )

                def do_test(message):
                    if not message or not message.strip():
                        return "（请输入测试消息）", ""
                    reply = engine.generate_reply(message)
                    messages = engine._build_messages(message)
                    debug = "\n\n".join(
                        [
                            f"[{m['role']}]: {m['content'][:200]}"
                            for m in messages
                        ]
                    )
                    return reply, debug

                test_btn.click(
                    fn=do_test,
                    inputs=[test_input],
                    outputs=[test_output, debug_prompt],
                )

            # ===================== Tab 4: 设置 =====================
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
                save_settings_btn = gr.Button(
                    "💾 保存设置", variant="primary"
                )

        # ================================================================
        # 全局保存逻辑
        # ================================================================
        def save_all(
            bot_name_val,
            user_name_val,
            relationship_val,
            persona_text_val,
            api_key_val,
            model_val,
            base_url_val,
            max_history_val,
            max_reply_length_val,
            examples_val,
        ):
            config.bot_name = bot_name_val
            config.user_name = user_name_val
            config.relationship = relationship_val
            config.persona_text = persona_text_val
            config.api_key = api_key_val
            config.model = model_val
            config.base_url = base_url_val
            config.max_history = int(max_history_val)
            config.max_reply_length = int(max_reply_length_val)
            config.examples = examples_val if examples_val else []

            save_config(config, config_path)
            persona.update_from_config(config)

            # 重建 AI client（API key / base_url 可能变更）
            engine.client = OpenAI(
                api_key=config.api_key, base_url=config.base_url
            )

            if on_config_changed:
                on_config_changed(config)

            return "✅ 设置已保存，立即生效！"

        # 两个保存按钮共用同一组输入
        save_inputs = [
            bot_name,
            user_name,
            relationship,
            persona_text,
            api_key,
            model,
            base_url,
            max_history,
            max_reply_length,
            examples_state,
        ]

        save_persona_btn.click(
            fn=save_all,
            inputs=save_inputs,
            outputs=[status],
        )

        save_settings_btn.click(
            fn=save_all,
            inputs=save_inputs,
            outputs=[status],
        )

    return app
