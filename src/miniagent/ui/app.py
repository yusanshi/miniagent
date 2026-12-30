"""Textual TUI for MiniAgent with advanced mouse selection and editing support."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rich.segment import Segment
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.strip import Strip
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Markdown, Static, TextArea

from miniagent.agent import (
    ContentDelta,
    MiniAgent,
    ThinkingDelta,
    ToolCallFinished,
    ToolCallStarted,
)
from miniagent.config import AgentConfig, load_config, resolve_config_path
from miniagent.ui.clipboard import close_clipboard_helpers, copy_to_os_clipboard
from miniagent.ui.term_colors import DEFAULT_TERMINAL_BG, blend_white_overlay, desaturate_rgb


class ChatInput(TextArea):
    """Multi-line chat input supporting mouse cursor placement, drag-select edit, and auto-copy."""

    # Disable Screen-level selection on the editor so TextArea's own editor
    # selection handles dragging, Backspace deletion, and typing replacement.
    ALLOW_SELECT = False

    class Submitted(Message):
        """Posted when the user submits the input with Enter."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    class MouseSelectionFinished(Message):
        """Posted when a mouse drag selection finishes with non-empty text."""

        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("soft_wrap", True)
        kwargs.setdefault("show_line_numbers", False)
        super().__init__(*args, **kwargs)
        self._window_focused = True
        self._input_history: list[str] = []
        self._history_index: int | None = None
        self._history_draft: str = ""
        self._last_auto_height: int | None = None

    def max_visible_lines(self) -> int:
        """Return max visible input lines: max(3, terminal_height // 2)."""
        screen_height = self.screen.size.height if self.is_mounted else 0
        if screen_height <= 0:
            screen_height = self.app.size.height
        return max(3, screen_height // 2)

    def update_auto_height(self) -> None:
        """Dynamically adjust input height between 1 and max_visible_lines()."""
        if not self.is_mounted:
            return
        max_lines = self.max_visible_lines()
        content_lines = max(1, self.wrapped_document.height)
        target_height = min(max_lines, content_lines)
        if self._last_auto_height != target_height:
            self._last_auto_height = target_height
            self.styles.height = target_height
            self.call_after_refresh(self.scroll_cursor_visible)

    def on_mount(self) -> None:
        self.update_auto_height()

    def on_resize(self, _event: events.Resize) -> None:
        self.update_auto_height()

    def on_text_area_changed(self, _event: TextArea.Changed) -> None:
        self.update_auto_height()

    def record_history(self, text: str) -> None:
        """Record a submitted message in current-session input history."""
        if text and (not self._input_history or self._input_history[-1] != text):
            self._input_history.append(text)
        self.reset_history_navigation()

    def reset_history_navigation(self) -> None:
        """Exit history browsing mode and discard any saved draft."""
        self._history_index = None
        self._history_draft = ""

    def _apply_history_text(self, text: str, *, cursor_at_top: bool) -> None:
        self.load_text(text)
        if cursor_at_top:
            if self.wrapped_document.height <= 1:
                self.cursor_location = (0, len(text))
            else:
                self.cursor_location = (0, 0)
        else:
            last_row = max(0, self.document.line_count - 1)
            last_col = len(self.document.get_line(last_row))
            self.cursor_location = (last_row, last_col)

    def action_cursor_up(self, select: bool = False) -> None:
        """Move cursor up within multi-line text, or recall older session history at top row."""
        if (
            not select
            and self.selection.start == self.selection.end
            and self._input_history
            and self._cursor_offset.y == 0
        ):
            if self._history_index is None:
                self._history_draft = self.text
                self._history_index = len(self._input_history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            else:
                return
            self._apply_history_text(
                self._input_history[self._history_index], cursor_at_top=True
            )
            return
        super().action_cursor_up(select=select)

    def action_cursor_down(self, select: bool = False) -> None:
        """Move cursor down within multi-line text, or advance session history at bottom row."""
        if (
            not select
            and self.selection.start == self.selection.end
            and self._history_index is not None
            and self._cursor_offset.y >= self.wrapped_document.height - 1
        ):
            if self._history_index < len(self._input_history) - 1:
                self._history_index += 1
                self._apply_history_text(
                    self._input_history[self._history_index], cursor_at_top=False
                )
            else:
                draft = self._history_draft
                self.reset_history_navigation()
                self._apply_history_text(draft, cursor_at_top=False)
            return
        super().action_cursor_down(select=select)

    @property
    def _draw_cursor(self) -> bool:
        if not self._window_focused:
            return False
        return super()._draw_cursor

    def set_window_focused(self, focused: bool) -> None:
        """Toggle between blinking solid white cursor and hidden software cursor (hardware cursor takes over)."""
        if self._window_focused == focused:
            return
        self._window_focused = focused
        if focused:
            self.cursor_blink = True
            self._restart_blink()
        else:
            self.cursor_blink = False
            self._pause_blink(visible=False)
        self._line_cache.clear()
        self.refresh()

    def get_cursor_terminal_position(self) -> tuple[int, int] | None:
        """Return 1-indexed (row, col) of the cursor in terminal coordinates, or None if off-screen."""
        scroll_x, scroll_y = self.scroll_offset
        cursor_x, cursor_y = self._cursor_offset
        rel_x = cursor_x - scroll_x
        rel_y = cursor_y - scroll_y
        if (
            rel_x < 0
            or rel_y < 0
            or rel_x >= self.content_region.width
            or rel_y >= self.content_region.height
        ):
            return None
        row = self.content_region.y + rel_y + 1
        col = self.content_region.x + rel_x + 1
        return row, col

    async def _on_mouse_down(self, event: events.MouseDown) -> None:
        """Clear any output-area selection and let TextArea position cursor or begin drag."""
        self.screen.clear_selection()
        await super()._on_mouse_down(event)

    async def _on_mouse_up(self, event: events.MouseUp) -> None:
        """Finalize mouse selection and emit auto-copy without clearing the selection."""
        was_selecting = self._selecting
        await super()._on_mouse_up(event)
        if was_selecting and self.selected_text:
            # Keep self.selection intact so Backspace deletes or typing replaces it.
            self.post_message(self.MouseSelectionFinished(self.selected_text))

    async def _on_key(self, event: events.Key) -> None:
        """Enter submits; Shift+Enter / Ctrl+J / Alt+Enter inserts a newline; keep focus locked."""
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self.text))
            return

        if event.key in ("shift+enter", "ctrl+j", "alt+enter"):
            event.stop()
            event.prevent_default()
            start, end = self.selection
            self._replace_via_keyboard("\n", start, end)
            return

        if event.key in ("tab", "shift+tab", "escape"):
            event.stop()
            event.prevent_default()
            return

        await super()._on_key(event)


class AccentBar(Widget):
    """Non-selectable 3/8-cell wide vertical accent bar ('▍', U+258D)."""

    ALLOW_SELECT = False
    can_focus = False

    def render_line(self, y: int) -> Strip:
        return Strip([Segment("▍", self.rich_style)], 1)


class MessageRow(Horizontal):
    """History message row pairing a vertical accent bar with message content."""

    can_focus = False

    def __init__(self, body: Widget, *, classes: str) -> None:
        super().__init__(classes=f"msg-row {classes}")
        self.body = body
        self.body.can_focus = False
        self.body.add_class("msg-body")

    def compose(self) -> ComposeResult:
        yield AccentBar(classes="msg-bar")
        yield self.body


class NonSelectableStatic(Static):
    """Static label inside the input block that does not intercept screen selection."""

    ALLOW_SELECT = False


class InputBox(Vertical):
    """Shaded input container that focuses ChatInput when clicked anywhere inside it."""

    ALLOW_SELECT = False

    def on_mouse_down(self, _event: events.MouseDown) -> None:
        self.screen.clear_selection()
        chat_input = self.query_one("#chat-input", ChatInput)
        if not chat_input.has_focus:
            chat_input.focus()


class MiniAgentApp(App[None]):
    """Interactive Coding Agent TUI."""

    TITLE = "MiniAgent"
    CSS_PATH = "styles.tcss"

    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit", show=False),
        Binding("ctrl+l", "clear_history", "Clear", show=False),
        Binding("ctrl+c", "handle_ctrl_c", "Clear or Quit", show=False, priority=True),
        Binding("ctrl+d", "handle_ctrl_d", "Quit if Empty", show=False, priority=True),
    ]

    def __init__(
        self,
        *,
        agent: MiniAgent | None = None,
        config_path: Path | None = None,
        config_error: str | None = None,
        enable_os_clipboard: bool = True,
        terminal_bg: tuple[int, int, int] | None = None,
        truecolor: bool | None = None,
    ) -> None:
        self.terminal_bg = terminal_bg
        self._truecolor_override = truecolor
        super().__init__(ansi_color=True)
        self.config_path = (
            config_path if config_path is not None else resolve_config_path()
        )
        self.agent = agent
        self.config_error = config_error
        self.enable_os_clipboard = enable_os_clipboard
        self.is_generating = False
        self.last_copied_text: str | None = None
        self._copy_notice_timer: Timer | None = None
        self._window_focused = True
        self._last_hardware_cursor_seq: str | None = None

        if self.agent is None and self.config_error is None:
            try:
                config = load_config(self.config_path)
                if not config.api_key:
                    self.config_error = f"请配置 api_key: {self.config_path}"
                else:
                    self.agent = MiniAgent(config)
            except FileNotFoundError:
                self.config_error = f"缺少配置: {self.config_path}"
            except Exception as exc:
                self.config_error = f"配置错误: {exc}"

    def _supports_truecolor(self) -> bool:
        if self._truecolor_override is not None:
            return self._truecolor_override
        color_system = self.console.color_system
        if color_system is not None:
            return color_system == "truecolor"
        return os.environ.get("COLORTERM", "").strip().lower() in {"truecolor", "24bit"}

    def get_css_variables(self) -> dict[str, str]:
        """Derive a translucent white-veil palette from the terminal background."""
        variables = super().get_css_variables()
        base = self.terminal_bg or DEFAULT_TERMINAL_BG
        if not self._supports_truecolor():
            base = desaturate_rgb(base)
        variables["input-bg"] = blend_white_overlay(base, 0.09)
        variables["scrollbar-thumb"] = blend_white_overlay(base, 0.24)
        variables["scrollbar-thumb-hover"] = blend_white_overlay(base, 0.36)
        variables["scrollbar-thumb-active"] = blend_white_overlay(base, 0.52)
        return variables

    def compose(self) -> ComposeResult:
        history = VerticalScroll(id="chat-history")
        history.can_focus = False
        yield history
        with InputBox(id="input-box"):
            with Horizontal(id="input-row"):
                yield NonSelectableStatic(">", id="input-prompt", markup=False)
                yield ChatInput(id="chat-input")
            with Horizontal(id="status-bar"):
                yield NonSelectableStatic("", id="status-copy", markup=False)
                yield NonSelectableStatic(
                    self._format_status_model(), id="status-model", markup=False
                )

    async def on_mount(self) -> None:
        if self.config_error:
            history = self.query_one("#chat-history", VerticalScroll)
            await history.mount(
                MessageRow(Static(self.config_error, markup=False), classes="msg-system")
            )
        self._ensure_input_focus()

    def on_unmount(self) -> None:
        if self._copy_notice_timer is not None:
            self._copy_notice_timer.stop()
            self._copy_notice_timer = None
        self._restore_terminal_cursor_defaults()
        close_clipboard_helpers()

    def _write_terminal(self, seq: str) -> None:
        self._last_hardware_cursor_seq = seq
        if self._driver is not None:
            self._driver.write(seq)

    def _sync_unfocused_hardware_cursor(self) -> None:
        """Park the terminal's native steady block cursor at ChatInput when unfocused.

        Terminals like GNOME Terminal render an unfocused hardware block cursor
        as a non-blinking hollow outline matching the exact cell dimensions.
        """
        if self._window_focused or not self.is_running or not self.is_mounted:
            return
        chat_input = self.query_one("#chat-input", ChatInput)
        pos = chat_input.get_cursor_terminal_position()
        if pos is None:
            self._write_terminal("\x1b[?25l")
            return
        row, col = pos
        self._write_terminal(f"\x1b[2 q\x1b]12;#ffffff\a\x1b[{row};{col}H\x1b[?25h")

    def _hide_hardware_cursor_for_focus(self) -> None:
        self._write_terminal("\x1b[?25l\x1b[0 q\x1b]112\a")

    def _restore_terminal_cursor_defaults(self) -> None:
        self._write_terminal("\x1b[0 q\x1b]112\a")

    def _ensure_input_focus(self) -> None:
        if not self.is_running or not self.is_mounted:
            return
        chat_input = self.query_one("#chat-input", ChatInput)
        if not chat_input.has_focus:
            chat_input.focus()

    def on_descendant_blur(self, event: events.DescendantBlur) -> None:
        """Keep cursor focus permanently locked to ChatInput."""
        if event.widget.id == "chat-input":
            self.call_after_refresh(self._ensure_input_focus)

    def on_mouse_up(self, _event: events.MouseUp) -> None:
        """Restore focus to ChatInput after any mouse interaction elsewhere."""
        self.call_after_refresh(self._ensure_input_focus)

    def on_resize(self, _event: events.Resize) -> None:
        if self.is_mounted:
            self.query_one("#chat-input", ChatInput).update_auto_height()
        if not self._window_focused:
            self.call_after_refresh(self._sync_unfocused_hardware_cursor)

    def on_app_blur(self, _event: events.AppBlur) -> None:
        """Switch to native terminal steady hollow block cursor when window loses focus."""
        self._window_focused = False
        if self.is_mounted:
            self.query_one("#chat-input", ChatInput).set_window_focused(False)
            self.call_after_refresh(self._sync_unfocused_hardware_cursor)

    def on_app_focus(self, _event: events.AppFocus) -> None:
        """Restore blinking white software cursor when window regains focus."""
        self._window_focused = True
        self._hide_hardware_cursor_for_focus()
        if self.is_mounted:
            chat_input = self.query_one("#chat-input", ChatInput)
            chat_input.set_window_focused(True)
            self._ensure_input_focus()

    def _format_status_model(self) -> str:
        if self.agent is None:
            return "未配置"
        cfg: AgentConfig = self.agent.config
        parts = [cfg.model]
        if cfg.model_reasoning_effort:
            parts.append(cfg.model_reasoning_effort)
        if self.is_generating:
            parts.append("…")
        return " · ".join(parts)

    def _refresh_status_model(self) -> None:
        self.query_one("#status-model", Static).update(self._format_status_model())

    def _show_copy_notice(self, text: str) -> None:
        status_copy = self.query_one("#status-copy", Static)
        status_copy.update(f"Copied {len(text)} characters")
        if self._copy_notice_timer is not None:
            self._copy_notice_timer.stop()
        self._copy_notice_timer = self.set_timer(2.0, self._clear_copy_notice)

    def _clear_copy_notice(self) -> None:
        self._copy_notice_timer = None
        if not self.is_running or not self.is_mounted:
            return
        nodes = self.query("#status-copy")
        if nodes:
            nodes.first(Static).update("")
            if not self._window_focused:
                self.call_after_refresh(self._sync_unfocused_hardware_cursor)

    @work(thread=True, group="clipboard")
    def _copy_to_os_clipboard_bg(self, text: str) -> None:
        copy_to_os_clipboard(text)

    def copy_to_clipboard(self, text: str) -> None:
        """Copy text via Textual OSC 52 and best-effort local OS clipboard backend."""
        if not text:
            return
        self.last_copied_text = text
        super().copy_to_clipboard(text)
        if self.enable_os_clipboard:
            self._copy_to_os_clipboard_bg(text)

    def _auto_copy_selection(self, text: str) -> None:
        if not text:
            return
        self.copy_to_clipboard(text)
        self._show_copy_notice(text)

    def on_text_selected(self, _event: events.TextSelected) -> None:
        """Auto-copy whenever the user finishes dragging a selection in output widgets."""
        selected = self.screen.get_selected_text()
        if selected:
            self._auto_copy_selection(selected)

    def on_chat_input_mouse_selection_finished(
        self, event: ChatInput.MouseSelectionFinished
    ) -> None:
        """Auto-copy whenever the user finishes dragging a selection in ChatInput."""
        self._auto_copy_selection(event.text)

    def action_handle_ctrl_c(self) -> None:
        """Clear input if non-empty; otherwise exit."""
        chat_input = self.query_one("#chat-input", ChatInput)
        if chat_input.text:
            chat_input.clear()
            chat_input.reset_history_navigation()
        else:
            self.exit()

    def action_handle_ctrl_d(self) -> None:
        """Exit if input is empty; do nothing when input is non-empty."""
        chat_input = self.query_one("#chat-input", ChatInput)
        if not chat_input.text:
            self.exit()

    async def action_clear_history(self) -> None:
        if self.is_generating:
            return
        history = self.query_one("#chat-history", VerticalScroll)
        await history.remove_children()
        if self.agent is not None:
            self.agent.reset()

    async def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        user_text = event.text.strip()
        if not user_text:
            return

        if user_text.lower() in {"exit", "quit"}:
            self.exit()
            return

        if self.is_generating:
            return

        chat_input = self.query_one("#chat-input", ChatInput)
        chat_input.record_history(user_text)
        chat_input.clear()

        history = self.query_one("#chat-history", VerticalScroll)
        await history.mount(
            MessageRow(Static(f"> {user_text}", markup=False), classes="msg-user")
        )
        history.scroll_end(animate=False)

        if self.agent is None:
            await history.mount(
                MessageRow(
                    Static(self.config_error or "未配置模型", markup=False),
                    classes="msg-error",
                )
            )
            history.scroll_end(animate=False)
            return

        self._run_agent_turn(user_text)

    @work(exclusive=True)
    async def _run_agent_turn(self, user_text: str) -> None:
        assert self.agent is not None
        self.is_generating = True
        self._refresh_status_model()

        history = self.query_one("#chat-history", VerticalScroll)
        thinking_widget: Static | None = None
        thinking_buf: list[str] = []
        assistant_widget: Markdown | None = None
        markdown_stream: Any = None

        try:
            async for ev in self.agent.stream_turn(user_text):
                if isinstance(ev, ThinkingDelta):
                    if thinking_widget is None:
                        thinking_widget = Static("", markup=False)
                        await history.mount(
                            MessageRow(thinking_widget, classes="msg-thinking")
                        )
                    thinking_buf.append(ev.text)
                    thinking_widget.update("".join(thinking_buf))
                    history.scroll_end(animate=False)

                elif isinstance(ev, ToolCallStarted):
                    if markdown_stream is not None:
                        await markdown_stream.stop()
                        markdown_stream = None
                        assistant_widget = None
                    thinking_widget = None
                    thinking_buf = []
                    args_preview = f"({ev.arguments})" if ev.arguments else "()"
                    await history.mount(
                        MessageRow(
                            Static(f"→ {ev.name}{args_preview}", markup=False),
                            classes="msg-tool",
                        )
                    )
                    history.scroll_end(animate=False)

                elif isinstance(ev, ToolCallFinished):
                    await history.mount(
                        MessageRow(
                            Static(f"← {ev.result}", markup=False),
                            classes="msg-tool",
                        )
                    )
                    history.scroll_end(animate=False)

                elif isinstance(ev, ContentDelta):
                    if assistant_widget is None:
                        assistant_widget = Markdown("")
                        await history.mount(
                            MessageRow(assistant_widget, classes="msg-assistant")
                        )
                        markdown_stream = Markdown.get_stream(assistant_widget)
                    await markdown_stream.write(ev.text)
                    history.scroll_end(animate=False)

        except Exception as exc:
            await history.mount(
                MessageRow(Static(f"Error: {exc}", markup=False), classes="msg-error")
            )
            history.scroll_end(animate=False)
        finally:
            if markdown_stream is not None:
                await markdown_stream.stop()
            self.is_generating = False
            self._refresh_status_model()
            history.scroll_end(animate=False)
            if not self._window_focused:
                self.call_after_refresh(self._sync_unfocused_hardware_cursor)
