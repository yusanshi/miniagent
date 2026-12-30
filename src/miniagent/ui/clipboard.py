"""Cross-platform local system clipboard helpers.

Used alongside Textual's OSC 52 escape sequence so copying works across:
1. Remote SSH / tmux / OSC 52-capable terminals (via Textual's OSC 52);
2. Native CLI clipboard utilities when installed (wl-copy, xclip, xsel, pbcopy, clip);
3. Built-in persistent PyGObject GTK3 clipboard helper on Linux Wayland / X11
   (works out of the box on Ubuntu + GNOME + Wayland even without wl-clipboard).
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path


def _get_clipboard_commands() -> list[list[str]]:
    """Return candidate OS clipboard write commands in preference order."""
    if sys.platform == "darwin":
        return [["pbcopy"]]

    if sys.platform.startswith("win"):
        return [["clip"]]

    commands: list[list[str]] = []
    if os.environ.get("WAYLAND_DISPLAY"):
        commands.append(["wl-copy"])
    if os.environ.get("DISPLAY"):
        commands.append(["xclip", "-selection", "clipboard"])
        commands.append(["xsel", "--clipboard", "--input"])
    return commands


class _GtkClipboardHelper:
    """Persistent GTK3 helper subprocess that owns and serves Linux clipboard data."""

    def __init__(self, backend: str) -> None:
        self.backend = backend
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._failed = False

    def _ensure_started(self) -> subprocess.Popen[str] | None:
        if self._failed:
            return None
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        env = os.environ.copy()
        env["GDK_BACKEND"] = self.backend
        try:
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--gtk-helper", self.backend],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
            )
            assert proc.stdout is not None
            ready = proc.stdout.readline().strip()
            if ready != "ready":
                proc.terminate()
                self._failed = True
                return None
            self._proc = proc
            return proc
        except OSError:
            self._failed = True
            return None

    def copy(self, text: str) -> str:
        """Send *text* to the helper. Returns 'ok', 'no_focus', or 'error'."""
        with self._lock:
            proc = self._ensure_started()
            if proc is None or proc.stdin is None or proc.stdout is None:
                return "error"
            try:
                proc.stdin.write(json.dumps({"text": text}) + "\n")
                proc.stdin.flush()
                reply = proc.stdout.readline().strip()
                return reply or "error"
            except OSError:
                self.close()
                return "error"

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=0.3)
        except subprocess.TimeoutExpired:
            proc.terminate()


_wayland_helper = _GtkClipboardHelper("wayland")
_x11_helper = _GtkClipboardHelper("x11")


def close_clipboard_helpers() -> None:
    """Cleanly stop any background GTK clipboard helper subprocesses."""
    _wayland_helper.close()
    _x11_helper.close()


atexit.register(close_clipboard_helpers)


def _copy_via_gtk_helper(text: str) -> bool:
    """Fallback using pre-installed PyGObject GTK3 on Linux Wayland/X11."""
    if not sys.platform.startswith("linux"):
        return False

    has_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
    has_x11 = bool(os.environ.get("DISPLAY"))
    if not has_wayland and not has_x11:
        return False

    copied = False
    if has_wayland:
        status = _wayland_helper.copy(text)
        if status == "ok":
            return True
        if status == "no_focus":
            copied = True

    if has_x11:
        status = _x11_helper.copy(text)
        if status == "ok":
            return True

    return copied


def copy_to_os_clipboard(text: str, timeout: float = 0.5) -> bool:
    """Best-effort write of *text* to the local OS clipboard.

    Returns True if a native clipboard backend accepted the text, False otherwise.
    Never raises on missing utilities or headless environments.
    """
    if not text:
        return False

    for cmd in _get_clipboard_commands():
        if not shutil.which(cmd[0]):
            continue
        try:
            # Note: wl-copy / xclip fork a background daemon to serve clipboard
            # requests on Linux, so avoid capturing stdout/stderr pipes that
            # would block waiting for the background child to close them.
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            assert proc.stdin is not None
            proc.stdin.write(text.encode("utf-8"))
            proc.stdin.close()
            try:
                returncode = proc.wait(timeout=timeout)
                if returncode == 0:
                    return True
            except subprocess.TimeoutExpired:
                # Some clipboard utilities stay resident briefly; stdin is already flushed.
                return True
        except OSError:
            continue

    return _copy_via_gtk_helper(text)


def _run_gtk_helper(backend: str) -> int:
    """Subprocess entry point that owns the GTK3 clipboard selection."""
    try:
        import gi

        gi.require_version("Gtk", "3.0")
        gi.require_version("Gdk", "3.0")
        from gi.repository import Gdk, GLib, Gtk
    except Exception:
        print("unavailable", flush=True)
        return 1

    if not Gtk.init_check([])[0]:
        print("unavailable", flush=True)
        return 1

    display = Gdk.Display.get_default()
    if display is None:
        print("unavailable", flush=True)
        return 1

    clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
    is_wayland = backend == "wayland" or "Wayland" in type(display).__name__

    print("ready", flush=True)

    def _apply_x11(text: str) -> None:
        clipboard.set_text(text, -1)
        clipboard.store()
        display.flush()
        print("ok", flush=True)

    def _apply_wayland(text: str) -> None:
        # Wayland compositors like GNOME Mutter require a briefly focused
        # surface to authorize wl_data_device.set_selection.
        win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        win.set_default_size(1, 1)
        win.set_decorated(False)
        win.set_skip_taskbar_hint(True)
        win.set_skip_pager_hint(True)
        win.set_accept_focus(True)
        win.set_opacity(0.0)
        done = {"value": False}

        def _finish(result: str) -> bool:
            if done["value"]:
                return False
            done["value"] = True
            clipboard.set_text(text, -1)
            clipboard.store()
            display.sync()
            GLib.idle_add(win.destroy)
            print(result, flush=True)
            return False

        def _on_focus_in(_widget, _event) -> bool:
            _finish("ok")
            return False

        win.connect("focus-in-event", _on_focus_in)
        win.show_all()
        win.present()
        GLib.timeout_add(150, _finish, "no_focus")

    def _on_stdin(source, condition) -> bool:
        if condition & GLib.IO_HUP and not (condition & GLib.IO_IN):
            Gtk.main_quit()
            return False
        line = source.readline()
        if not line:
            Gtk.main_quit()
            return False
        try:
            payload = json.loads(line)
            text = payload.get("text", "")
        except json.JSONDecodeError:
            print("error", flush=True)
            return True
        if is_wayland:
            _apply_wayland(text)
        else:
            _apply_x11(text)
        return True

    GLib.io_add_watch(sys.stdin, GLib.IO_IN | GLib.IO_HUP, _on_stdin)
    Gtk.main()
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--gtk-helper":
        raise SystemExit(_run_gtk_helper(sys.argv[2]))
