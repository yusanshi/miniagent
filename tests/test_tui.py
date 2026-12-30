"""Automated tests for MiniAgent TUI mouse selection, editing, cursor placement, and streaming."""

from __future__ import annotations

import os
import pty
import select
import threading
import time
import unittest
from types import SimpleNamespace

from rich.color import Color as RichColor, ColorSystem
from textual import events
from textual.widgets import Static

from miniagent.agent import MiniAgent
from miniagent.config import AgentConfig
from miniagent.ui.app import AccentBar, ChatInput, MessageRow, MiniAgentApp
from miniagent.ui.term_colors import (
    blend_white_overlay,
    desaturate_rgb,
    maybe_enable_truecolor,
    parse_osc11_response,
    query_terminal_background,
)


class _FakeAsyncStream:
    def __init__(self, chunks: list[SimpleNamespace]) -> None:
        self._chunks = chunks

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for chunk in self._chunks:
            yield chunk


class _FakeCompletions:
    def __init__(self, rounds: list[list[SimpleNamespace]]) -> None:
        self._rounds = list(rounds)
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        chunks = self._rounds.pop(0)
        return _FakeAsyncStream(chunks)


class _FakeOpenAIClient:
    def __init__(self, rounds: list[list[SimpleNamespace]]) -> None:
        self.completions = _FakeCompletions(rounds)
        self.chat = SimpleNamespace(completions=self.completions)


def _chunk(*, content: str | None = None, reasoning: str | None = None, tool_calls=None):
    delta = SimpleNamespace(
        content=content,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
    )
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class MiniAgentTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_click_moves_cursor_in_chat_input(self) -> None:
        """Feature 3: Clicking inside the input box moves the cursor to the clicked position."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            chat_input.load_text("hello world\nsecond line")
            await pilot.pause()

            # Click on row 0, col 5 (space between "hello" and "world").
            # Offset accounts for the widget's 1-cell border/padding via content_offset.
            ox, oy = chat_input.content_offset
            await pilot.click(chat_input, offset=(ox + 5, oy + 0))
            await pilot.pause()
            self.assertEqual(chat_input.cursor_location, (0, 5))

            # Type at the newly clicked position.
            await pilot.press("!")
            await pilot.pause()
            self.assertEqual(chat_input.text, "hello! world\nsecond line")

            # Click on row 1, col 6 (space between "second" and "line").
            await pilot.click(chat_input, offset=(ox + 6, oy + 1))
            await pilot.pause()
            self.assertEqual(chat_input.cursor_location, (1, 6))

            # Clicking without dragging must not overwrite clipboard.
            self.assertIsNone(app.last_copied_text)

    async def test_drag_select_in_input_auto_copies_and_backspace_deletes(self) -> None:
        """Features 1 & 2: Mouse drag in input auto-copies AND Backspace deletes selection."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            chat_input.load_text("abcdefg")
            await pilot.pause()

            ox, oy = chat_input.content_offset
            # Drag from col 1 ('b') to col 5 (exclusive -> "bcde").
            await pilot.mouse_down(chat_input, offset=(ox + 1, oy))
            await pilot.hover(chat_input, offset=(ox + 5, oy))
            await pilot.mouse_up(chat_input, offset=(ox + 5, oy))
            await pilot.pause()

            # Feature 1: Auto-copied to clipboard.
            self.assertEqual(app.last_copied_text, "bcde")
            self.assertEqual(app.clipboard, "bcde")
            # Selection stays intact so keyboard edits operate on it.
            self.assertEqual(chat_input.selected_text, "bcde")

            # Feature 2 (delete): Backspace deletes only the selected substring.
            await pilot.press("backspace")
            await pilot.pause()
            self.assertEqual(chat_input.text, "afg")
            self.assertEqual(chat_input.selected_text, "")

    async def test_drag_select_in_input_auto_copies_and_typing_replaces(self) -> None:
        """Features 1 & 2: Mouse drag in input auto-copies AND typing replaces selection."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            chat_input.load_text("hello world")
            await pilot.pause()

            ox, oy = chat_input.content_offset
            # Drag across "world" (cols 6..11).
            await pilot.mouse_down(chat_input, offset=(ox + 6, oy))
            await pilot.hover(chat_input, offset=(ox + 11, oy))
            await pilot.mouse_up(chat_input, offset=(ox + 11, oy))
            await pilot.pause()

            self.assertEqual(app.last_copied_text, "world")
            self.assertEqual(chat_input.selected_text, "world")

            # Feature 2 (replace): Typing replaces the highlighted selection.
            await pilot.press("T", "U", "I")
            await pilot.pause()
            self.assertEqual(chat_input.text, "hello TUI")

    async def test_drag_select_in_chat_output_auto_copies(self) -> None:
        """Feature 1: Mouse drag over chat output auto-copies selected text to clipboard."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            history = app.query_one("#chat-history")
            msg = Static("CopyableOutputText123", id="test-output", markup=False)
            await history.mount(msg)
            await pilot.pause()

            ox, oy = msg.content_offset
            # Screen cell selection is inclusive on both ends: cols 8..13 -> "Output".
            await pilot.mouse_down(msg, offset=(ox + 8, oy))
            await pilot.hover(msg, offset=(ox + 13, oy))
            await pilot.mouse_up(msg, offset=(ox + 13, oy))
            await pilot.pause()

            self.assertEqual(app.last_copied_text, "Output")
            self.assertEqual(app.clipboard, "Output")
            status_copy = app.query_one("#status-copy", Static)
            self.assertEqual(str(status_copy.render()), "Copied 6 characters")

            # Clicking ChatInput clears output selection without overwriting clipboard.
            chat_input = app.query_one("#chat-input", ChatInput)
            ix, iy = chat_input.content_offset
            await pilot.click(chat_input, offset=(ix, iy))
            await pilot.pause()
            self.assertIsNone(app.screen.get_selected_text())
            self.assertEqual(app.last_copied_text, "Output")

    async def test_cjk_click_and_drag_select_in_input(self) -> None:
        """CJK wide characters: mouse click positioning and drag-select auto-copy + replace."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            chat_input.load_text("你好世界abc")
            await pilot.pause()

            ox, oy = chat_input.content_offset
            # Each CJK char occupies 2 cells: "你"(0..1), "好"(2..3), "世"(4..5), "界"(6..7).
            # Drag from cell 2 to cell 6 -> selects "好世".
            await pilot.mouse_down(chat_input, offset=(ox + 2, oy))
            await pilot.hover(chat_input, offset=(ox + 6, oy))
            await pilot.mouse_up(chat_input, offset=(ox + 6, oy))
            await pilot.pause()

            self.assertEqual(app.last_copied_text, "好世")
            self.assertEqual(chat_input.selected_text, "好世")

            # Replace selected CJK text with new text.
            await pilot.press("X")
            await pilot.pause()
            self.assertEqual(chat_input.text, "你X界abc")

    async def test_ctrl_j_inserts_newline_without_submitting(self) -> None:
        """Ctrl+J inserts a newline in ChatInput rather than submitting."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            chat_input.load_text("line1")
            chat_input.cursor_location = (0, 5)
            await pilot.press("ctrl+j", "2")
            await pilot.pause()
            self.assertEqual(chat_input.text, "line1\n2")

    async def test_ctrl_d_and_ctrl_c_with_input(self) -> None:
        """With input: Ctrl+D does nothing (not even delete_right); Ctrl+C clears input."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            chat_input.load_text("hello")
            chat_input.cursor_location = (0, 1)
            await pilot.pause()

            # Ctrl+D with input must have no effect (no exit, no delete_right).
            await pilot.press("ctrl+d")
            await pilot.pause()
            self.assertTrue(app.is_running)
            self.assertEqual(chat_input.text, "hello")
            self.assertEqual(chat_input.cursor_location, (0, 1))

            # Ctrl+C with input clears input without exiting.
            await pilot.press("ctrl+c")
            await pilot.pause()
            self.assertTrue(app.is_running)
            self.assertEqual(chat_input.text, "")

    async def test_ctrl_c_exits_when_input_empty(self) -> None:
        """With empty input, Ctrl+C exits the app."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            self.assertEqual(chat_input.text, "")
            await pilot.press("ctrl+c")
            await pilot.pause()
            self.assertFalse(app.is_running)

    async def test_ctrl_d_exits_when_input_empty(self) -> None:
        """With empty input, Ctrl+D exits the app."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            self.assertEqual(chat_input.text, "")
            await pilot.press("ctrl+d")
            await pilot.pause()
            self.assertFalse(app.is_running)

    async def test_ui_layout_model_bottom_right_prompt_and_thin_scrollbar(self) -> None:
        """Verify bottom-right model display, borderless shaded input with '>', and thin scrollbar."""
        agent = MiniAgent(
            AgentConfig(
                model="deepseek-flash",
                base_url="https://api.deepseek.com/",
                api_key="test-key",
                model_reasoning_effort="high",
            ),
            client=_FakeOpenAIClient(rounds=[]),
        )
        app = MiniAgentApp(agent=agent, enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            status_model = app.query_one("#status-model", Static)
            chat_input = app.query_one("#chat-input", ChatInput)
            input_prompt = app.query_one("#input-prompt", Static)
            history = app.query_one("#chat-history")

            # 1. Model & reasoning effort at bottom-right corner inside the shaded InputBox.
            input_box = app.query_one("#input-box")
            self.assertEqual(str(status_model.render()), "deepseek-flash · high")
            self.assertEqual(status_model.region.bottom, app.screen.region.bottom)
            self.assertGreater(status_model.region.x, app.screen.region.width // 2)
            self.assertTrue(input_box.region.contains_region(status_model.region))
            self.assertEqual(
                status_model.styles.background, input_box.styles.background
            )

            # 2. Borderless shaded input block with leading '>'.
            self.assertEqual(str(input_prompt.render()), ">")
            self.assertEqual(chat_input.styles.border_top[0], "")
            self.assertEqual(chat_input.styles.border_left[0], "")
            self.assertLess(input_prompt.region.x, chat_input.region.x)

            # 3. Thin vertical scrollbar (width = 1) flush against screen right edge,
            #    aligned between history and input, with flush-left/right user message bar
            #    and terminal transparency support (ansi_default).
            self.assertEqual(history.styles.scrollbar_size_vertical, 1)
            self.assertEqual(chat_input.styles.scrollbar_size_vertical, 1)
            self.assertEqual(
                chat_input.styles.scrollbar_color, history.styles.scrollbar_color
            )
            self.assertEqual(
                chat_input.styles.scrollbar_color_hover,
                history.styles.scrollbar_color_hover,
            )
            self.assertEqual(
                chat_input.styles.scrollbar_color_active,
                history.styles.scrollbar_color_active,
            )
            self.assertEqual(
                chat_input.styles.scrollbar_gutter, history.styles.scrollbar_gutter
            )
            self.assertTrue(app.ansi_color)
            self.assertEqual(app.screen.styles.background.ansi, -1)
            self.assertEqual(input_prompt.region.x, 0)
            for i in range(40):
                await history.mount(
                    MessageRow(Static(f"Line {i}", markup=False), classes="msg-user")
                )
            chat_input.load_text("\n".join(f"row {i}" for i in range(20)))
            await pilot.pause()
            first_user_msg = history.query(".msg-user").first()
            bar = first_user_msg.query_one(AccentBar)
            self.assertEqual(bar.render_line(0).text, "▍")
            self.assertEqual(first_user_msg.region.x, 0)
            self.assertEqual(
                first_user_msg.region.right, history.vertical_scrollbar.region.x
            )

            # Thinking bar must NOT inherit italic style from thinking body.
            thinking_row = MessageRow(Static("thought", markup=False), classes="msg-thinking")
            await history.mount(thinking_row)
            await pilot.pause()
            thinking_bar = thinking_row.query_one(AccentBar)
            self.assertFalse(bool(thinking_bar.rich_style.italic))
            self.assertTrue(bool(thinking_row.body.rich_style.italic))
            self.assertEqual(history.region.width, app.screen.region.width)
            self.assertEqual(
                history.vertical_scrollbar.region.right, app.screen.region.right
            )
            self.assertEqual(
                chat_input.vertical_scrollbar.region.x,
                history.vertical_scrollbar.region.x,
            )
            self.assertEqual(
                chat_input.vertical_scrollbar.region.right, app.screen.region.right
            )

    async def test_chat_input_always_retains_focus(self) -> None:
        """ChatInput stays focused after clicking history, dragging selection, or pressing Tab/Escape."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            history = app.query_one("#chat-history")
            chat_input = app.query_one("#chat-input", ChatInput)
            msg = Static("Selectable history text", id="hist-msg", markup=False)
            await history.mount(msg)
            await pilot.pause()

            self.assertTrue(chat_input.has_focus)

            # Clicking chat history does not steal focus from ChatInput.
            await pilot.click(msg, offset=(2, 0))
            await pilot.pause()
            self.assertTrue(chat_input.has_focus)

            # Drag-selecting in chat history auto-copies AND keeps ChatInput focused.
            ox, oy = msg.content_offset
            await pilot.mouse_down(msg, offset=(ox, oy))
            await pilot.hover(msg, offset=(ox + 9, oy))
            await pilot.mouse_up(msg, offset=(ox + 9, oy))
            await pilot.pause()
            self.assertEqual(app.last_copied_text, "Selectable")
            self.assertEqual(
                str(app.query_one("#status-copy", Static).render()),
                "Copied 10 characters",
            )
            self.assertTrue(chat_input.has_focus)

            # Typing immediately goes into ChatInput without needing to click it first.
            await pilot.press("h", "i")
            await pilot.pause()
            self.assertEqual(chat_input.text, "hi")

            # Pressing Tab or Escape does not blur ChatInput.
            await pilot.press("tab", "escape")
            await pilot.pause()
            self.assertTrue(chat_input.has_focus)

            # Even programmatic blur restores focus automatically.
            app.set_focus(None)
            await pilot.pause()
            self.assertTrue(chat_input.has_focus)

    async def test_cursor_white_blinking_and_hollow_on_window_blur(self) -> None:
        """Cursor is true white (non-reversed) when focused, and hands off to native steady block hardware cursor on AppBlur."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            chat_input.load_text("hello")
            chat_input.cursor_location = (0, 5)
            await pilot.pause()

            # Focused: pure white background WITHOUT reverse flag, blinking enabled.
            cursor_style = chat_input.get_component_rich_style("text-area--cursor")
            self.assertEqual(cursor_style.bgcolor.name, "#ffffff")
            self.assertFalse(bool(cursor_style.reverse))
            self.assertTrue(chat_input.cursor_blink)

            # Terminal window loses focus -> stops blinking, hides software cursor,
            # and parks terminal's native steady block cursor at exact (row, col).
            app.post_message(events.AppBlur())
            await pilot.pause()
            self.assertFalse(chat_input.cursor_blink)
            self.assertFalse(chat_input._draw_cursor)
            row, col = chat_input.get_cursor_terminal_position()
            self.assertEqual(
                app._last_hardware_cursor_seq,
                f"\x1b[2 q\x1b]12;#ffffff\a\x1b[{row};{col}H\x1b[?25h",
            )

            # Terminal window regains focus -> hides hardware cursor & resumes white blinking.
            app.post_message(events.AppFocus())
            await pilot.pause()
            self.assertTrue(chat_input.cursor_blink)
            self.assertEqual(
                app._last_hardware_cursor_seq,
                "\x1b[?25l\x1b[0 q\x1b]112\a",
            )

    async def test_input_background_blends_white_overlay_over_terminal_bg(self) -> None:
        """OSC 11 parser + frosted translucent white overlay computed over terminal background."""
        self.assertEqual(
            parse_osc11_response("\x1b]11;rgb:1717/1414/2121\x1b\\"), (0x17, 0x14, 0x21)
        )
        self.assertEqual(
            parse_osc11_response("\x1b]11;rgb:30/0a/24\x07"), (0x30, 0x0A, 0x24)
        )
        base = (0x30, 0x0A, 0x24)
        expected_bg = blend_white_overlay(base, 0.09)

        app = MiniAgentApp(
            config_error="test preview",
            enable_os_clipboard=False,
            terminal_bg=base,
            truecolor=True,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            input_box = app.query_one("#input-box")
            chat_input = app.query_one("#chat-input", ChatInput)
            self.assertEqual(input_box.styles.background.hex.lower(), expected_bg)
            self.assertEqual(chat_input.styles.background.hex.lower(), expected_bg)

    async def test_non_truecolor_desaturates_tinted_terminal_bg_to_grayscale(self) -> None:
        """On 256-color terminals, navy Termius Dark bg desaturates to neutral gray instead of blue #17."""
        termius_navy = (0x14, 0x17, 0x29)
        expected_gray = blend_white_overlay(desaturate_rgb(termius_navy), 0.09)

        app = MiniAgentApp(
            config_error="test preview",
            enable_os_clipboard=False,
            terminal_bg=termius_navy,
            truecolor=False,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            input_bg_hex = app.query_one("#input-box").styles.background.hex.lower()
            self.assertEqual(input_bg_hex, expected_gray)
            # Confirm Rich 256-color quantization lands on the grayscale ramp (232..255),
            # never on saturated color-cube blue (17).
            downgraded = RichColor.parse(input_bg_hex).downgrade(ColorSystem.EIGHT_BIT)
            self.assertGreaterEqual(downgraded.number, 232)
            self.assertLessEqual(downgraded.number, 255)

    def test_maybe_enable_truecolor_for_ssh_termius_and_guards(self) -> None:
        """Auto-enables COLORTERM=truecolor when OSC 11 succeeds on modern 256color SSH terminals."""
        env_termius = {"TERM": "xterm-256color"}
        self.assertTrue(maybe_enable_truecolor((0x14, 0x17, 0x29), environ=env_termius))
        self.assertEqual(env_termius.get("COLORTERM"), "truecolor")

        # macOS Terminal.app does not support TrueColor -> must not force it.
        env_apple = {"TERM": "xterm-256color", "TERM_PROGRAM": "Apple_Terminal"}
        self.assertFalse(maybe_enable_truecolor((0x14, 0x17, 0x29), environ=env_apple))
        self.assertNotIn("COLORTERM", env_apple)

        # No OSC 11 reply or legacy TERM -> must not force it.
        env_no_osc = {"TERM": "xterm-256color"}
        self.assertFalse(maybe_enable_truecolor(None, environ=env_no_osc))
        env_linux = {"TERM": "linux"}
        self.assertFalse(maybe_enable_truecolor((0x14, 0x17, 0x29), environ=env_linux))

        # Respect explicit COLORTERM if already set.
        env_explicit = {"TERM": "xterm-256color", "COLORTERM": "16"}
        self.assertFalse(maybe_enable_truecolor((0x14, 0x17, 0x29), environ=env_explicit))
        self.assertEqual(env_explicit["COLORTERM"], "16")

    async def test_chat_input_dynamic_height_and_overflow_scrollbar(self) -> None:
        """ChatInput starts at 1 line, grows with content up to max(3, height//2), and shows scrollbar on overflow."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(60, 20)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            await pilot.pause()

            # Initial empty state: 1 line, no scrollbar.
            self.assertEqual(chat_input.region.height, 1)
            self.assertFalse(chat_input.show_vertical_scrollbar)

            # Adding explicit newlines expands height up to content lines without scrollbar.
            chat_input.load_text("a\nb\nc\nd")
            await pilot.pause()
            self.assertEqual(chat_input.region.height, 4)
            self.assertFalse(chat_input.show_vertical_scrollbar)

            # Soft-wrapped long single line expands height automatically.
            chat_input.load_text("x" * 130)
            await pilot.pause()
            self.assertGreaterEqual(chat_input.region.height, 3)
            self.assertFalse(chat_input.show_vertical_scrollbar)

            # Exactly max_lines (= max(3, 20 // 2) = 10): capped at 10, no scrollbar yet.
            chat_input.load_text("\n".join(f"line {i}" for i in range(10)))
            await pilot.pause()
            self.assertEqual(chat_input.region.height, 10)
            self.assertFalse(chat_input.show_vertical_scrollbar)

            # More than max_lines (15 > 10): height stays 10 and vertical scrollbar appears.
            chat_input.load_text("\n".join(f"line {i}" for i in range(15)))
            await pilot.pause()
            self.assertEqual(chat_input.region.height, 10)
            self.assertTrue(chat_input.show_vertical_scrollbar)

            # Clearing shrinks back to 1 line and hides scrollbar.
            chat_input.clear()
            await pilot.pause()
            self.assertEqual(chat_input.region.height, 1)
            self.assertFalse(chat_input.show_vertical_scrollbar)

        # Very short terminal (height=5): max lines floors at max(3, 5 // 2) = 3.
        small_app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with small_app.run_test(size=(60, 5)) as pilot:
            chat_input = small_app.query_one("#chat-input", ChatInput)
            chat_input.load_text("1\n2\n3\n4\n5")
            await pilot.pause()
            self.assertEqual(chat_input.region.height, 3)
            self.assertTrue(chat_input.show_vertical_scrollbar)

    def test_query_terminal_background_drains_delayed_split_osc11_and_da1(self) -> None:
        """Delayed/chunked OSC 11 + DA1 responses are fully drained with zero leftover bytes."""
        master_fd, slave_fd = pty.openpty()
        try:
            def _fake_terminal() -> None:
                # Wait for query bytes from slave.
                ready, _, _ = select.select([master_fd], [], [], 1.0)
                if not ready:
                    return
                _ = os.read(master_fd, 64)
                # Simulate >80ms terminal latency + chunked OSC 11 & DA1 reply.
                time.sleep(0.12)
                os.write(master_fd, b"\x1b]11;rgb:2727/")
                time.sleep(0.02)
                os.write(master_fd, b"2727/2727\x1b\\")
                time.sleep(0.01)
                os.write(master_fd, b"\x1b[?62;22c")

            t = threading.Thread(target=_fake_terminal, daemon=True)
            t.start()
            rgb = query_terminal_background(timeout=0.5, in_fd=slave_fd, out_fd=slave_fd)
            t.join(timeout=1.0)

            self.assertEqual(rgb, (0x27, 0x27, 0x27))
            # Verify zero unread bytes remain on slave_fd to leak into Textual.
            leftover, _, _ = select.select([slave_fd], [], [], 0.02)
            self.assertEqual(leftover, [])
        finally:
            os.close(master_fd)
            os.close(slave_fd)

    def test_query_terminal_background_exits_fast_when_osc11_unsupported(self) -> None:
        """If terminal ignores OSC 11 and only replies to DA1, returns None immediately."""
        master_fd, slave_fd = pty.openpty()
        try:
            def _fake_terminal_no_osc11() -> None:
                ready, _, _ = select.select([master_fd], [], [], 1.0)
                if not ready:
                    return
                _ = os.read(master_fd, 64)
                os.write(master_fd, b"\x1b[?1;2c")

            t = threading.Thread(target=_fake_terminal_no_osc11, daemon=True)
            t.start()
            start = time.monotonic()
            rgb = query_terminal_background(
                timeout=0.8, post_da1_grace=0.05, in_fd=slave_fd, out_fd=slave_fd
            )
            elapsed = time.monotonic() - start
            t.join(timeout=1.0)

            self.assertIsNone(rgb)
            self.assertLess(elapsed, 0.25)
            leftover, _, _ = select.select([slave_fd], [], [], 0.02)
            self.assertEqual(leftover, [])
        finally:
            os.close(master_fd)
            os.close(slave_fd)

    def test_query_terminal_background_handles_da1_before_async_osc11(self) -> None:
        """If terminal/tmux replies to DA1 *before* OSC 11, still drains OSC 11 with zero leftover."""
        master_fd, slave_fd = pty.openpty()
        try:
            def _fake_async_terminal() -> None:
                ready, _, _ = select.select([master_fd], [], [], 1.0)
                if not ready:
                    return
                _ = os.read(master_fd, 64)
                # DA1 arrives immediately, while async OSC 11 arrives 60ms later.
                os.write(master_fd, b"\x1b[?1;2c")
                time.sleep(0.06)
                os.write(master_fd, b"\x1b]11;rgb:2727/2727/2727\x1b\\")

            t = threading.Thread(target=_fake_async_terminal, daemon=True)
            t.start()
            rgb = query_terminal_background(
                timeout=0.8, post_da1_grace=0.35, in_fd=slave_fd, out_fd=slave_fd
            )
            t.join(timeout=1.0)

            self.assertEqual(rgb, (0x27, 0x27, 0x27))
            leftover, _, _ = select.select([slave_fd], [], [], 0.02)
            self.assertEqual(leftover, [])
        finally:
            os.close(master_fd)
            os.close(slave_fd)

    async def test_up_down_session_input_history_and_draft_restore(self) -> None:
        """Up/Down navigates current-session input history, restores draft, and respects multi-line cursor."""
        app = MiniAgentApp(config_error="test preview", enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)

            # Submit three inputs (with a consecutive duplicate to verify dedup).
            for msg in ("first cmd", "first cmd", "lineA\nlineB", "third cmd"):
                chat_input.load_text(msg)
                await pilot.press("enter")
                await pilot.pause()

            # Type an unfinished draft, then press Up to browse history.
            chat_input.load_text("my draft")
            chat_input.cursor_location = (0, 8)
            await pilot.pause()

            await pilot.press("up")
            await pilot.pause()
            self.assertEqual(chat_input.text, "third cmd")
            self.assertEqual(chat_input.cursor_location, (0, len("third cmd")))

            await pilot.press("up")
            await pilot.pause()
            self.assertEqual(chat_input.text, "lineA\nlineB")
            # Multi-line entry recalled via Up places cursor on top row so Up continues smoothly.
            self.assertEqual(chat_input.cursor_location, (0, 0))

            # Pressing Down on row 0 of multi-line entry moves to row 1 first, NOT skipping entry.
            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(chat_input.text, "lineA\nlineB")
            self.assertEqual(chat_input.cursor_location[0], 1)

            # Pressing Up from row 1 moves back to row 0 first (normal multi-line navigation).
            await pilot.press("up")
            await pilot.pause()
            self.assertEqual(chat_input.text, "lineA\nlineB")
            self.assertEqual(chat_input.cursor_location[0], 0)

            # Now on row 0, pressing Up goes to oldest entry ("first cmd"), deduplicated.
            await pilot.press("up")
            await pilot.pause()
            self.assertEqual(chat_input.text, "first cmd")

            # Pressing Up at oldest entry stays clamped at "first cmd".
            await pilot.press("up")
            await pilot.pause()
            self.assertEqual(chat_input.text, "first cmd")

            # Walk forward with Down: "first cmd" -> "lineA\nlineB" -> "third cmd" -> "my draft".
            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(chat_input.text, "lineA\nlineB")
            self.assertEqual(chat_input.cursor_location, (1, len("lineB")))

            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(chat_input.text, "third cmd")

            await pilot.press("down")
            await pilot.pause()
            self.assertEqual(chat_input.text, "my draft")

            # Ctrl+C while browsing history clears input and resets navigation.
            await pilot.press("up")
            await pilot.pause()
            self.assertEqual(chat_input.text, "third cmd")
            await pilot.press("ctrl+c")
            await pilot.pause()
            self.assertEqual(chat_input.text, "")
            await pilot.press("up")
            await pilot.pause()
            self.assertEqual(chat_input.text, "third cmd")

    async def test_streaming_agent_with_thinking_and_tool_call(self) -> None:
        """End-to-end streaming turn with thinking trace, tool call, and final Markdown reply."""
        tool_delta = SimpleNamespace(
            index=0,
            id="call_1",
            type="function",
            function=SimpleNamespace(name="get_current_time", arguments="{}"),
        )
        fake_client = _FakeOpenAIClient(
            rounds=[
                [
                    _chunk(reasoning="Need current time."),
                    _chunk(tool_calls=[tool_delta]),
                ],
                [
                    _chunk(reasoning="Now format answer."),
                    _chunk(content="The time is "),
                    _chunk(content="**ready**."),
                ],
            ]
        )
        agent = MiniAgent(
            AgentConfig(
                model="deepseek-flash",
                base_url="https://api.deepseek.com/",
                api_key="test-key",
                model_reasoning_effort="high",
            ),
            client=fake_client,
        )
        app = MiniAgentApp(agent=agent, enable_os_clipboard=False)
        async with app.run_test(size=(100, 30)) as pilot:
            chat_input = app.query_one("#chat-input", ChatInput)
            chat_input.load_text("what time is it?")
            await pilot.press("enter")
            # Wait for background worker to finish streaming.
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            self.assertEqual(len(fake_client.completions.calls), 2)
            # Verify reasoning_content was preserved in-turn before tool call round 2.
            second_call_messages = fake_client.completions.calls[1]["messages"]
            assistant_round_1 = [
                m for m in second_call_messages if m.get("role") == "assistant"
            ][0]
            self.assertEqual(assistant_round_1.get("reasoning_content"), "Need current time.")
            self.assertEqual(chat_input.text, "")

            # Assistant 1-line Markdown reply must not have an extra trailing blank row.
            assistant_row = app.query_one(".msg-assistant", MessageRow)
            self.assertEqual(assistant_row.region.height, 1)
            self.assertEqual(assistant_row.query_one(AccentBar).region.height, 1)


if __name__ == "__main__":
    unittest.main()
