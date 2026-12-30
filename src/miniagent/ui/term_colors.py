"""Terminal background color detection (OSC 11) and translucent overlay blending."""

from __future__ import annotations

import os
import re
import select
import sys
import time

DEFAULT_TERMINAL_BG: tuple[int, int, int] = (23, 20, 33)

_OSC11_RE = re.compile(
    r"\x1b\]11;rgba?:([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})/([0-9a-fA-F]{1,4})(?:/[0-9a-fA-F]{1,4})?(?:\x07|\x1b\\)",
    re.IGNORECASE,
)
# Primary Device Attributes (DA1) reply sent after `\x1b[c`, e.g. `\x1b[?62;22c` or `\x1b[1;2c`.
_DA1_RE = re.compile(r"\x1b\[\??[0-9;]*c")


def _scale_hex_channel(value: str) -> int:
    """Scale a 1-to-4 hex digit X11 color channel into 0..255."""
    max_val = (1 << (4 * len(value))) - 1
    return round(int(value, 16) * 255 / max_val)


def parse_osc11_response(data: str) -> tuple[int, int, int] | None:
    """Parse an OSC 11 terminal response into an (r, g, b) 8-bit tuple."""
    match = _OSC11_RE.search(data)
    if not match:
        return None
    r, g, b = (_scale_hex_channel(ch) for ch in match.groups())
    return (r, g, b)


def desaturate_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Convert an RGB tuple to neutral grayscale using perceptual luminance.

    Used on non-truecolor (256/16-color) terminals so dark tinted backgrounds
    (such as navy/slate themes) quantize onto the neutral grayscale ramp
    instead of jumping into saturated color-cube blues/purples.
    """
    r, g, b = rgb
    luma = round(0.2126 * r + 0.7152 * g + 0.0722 * b)
    return (luma, luma, luma)


def blend_white_overlay(rgb: tuple[int, int, int], alpha: float) -> str:
    """Composite a translucent white overlay rgba(255, 255, 255, alpha) over *rgb*."""
    alpha = max(0.0, min(1.0, alpha))
    r, g, b = rgb
    nr = round(r * (1.0 - alpha) + 255 * alpha)
    ng = round(g * (1.0 - alpha) + 255 * alpha)
    nb = round(b * (1.0 - alpha) + 255 * alpha)
    return f"#{nr:02x}{ng:02x}{nb:02x}"


def maybe_enable_truecolor(
    terminal_bg: tuple[int, int, int] | None,
    *,
    environ: dict[str, str] | None = None,
) -> bool:
    """Auto-enable COLORTERM=truecolor for modern SSH terminals that omit it.

    SSH clients such as Termius support 24-bit TrueColor natively (and answer
    OSC 11 with 16-bit RGB), but OpenSSH usually strips `COLORTERM` across SSH
    sessions, causing Rich/Textual to downgrade to 256 colors.
    """
    env = os.environ if environ is None else environ
    if env.get("COLORTERM") or env.get("NO_COLOR") is not None:
        return False
    if terminal_bg is None:
        return False
    if env.get("TERM_PROGRAM") == "Apple_Terminal":
        return False

    term = env.get("TERM", "").lower()
    modern_markers = ("256color", "direct", "truecolor", "kitty", "ghostty", "alacritty", "wezterm")
    if any(marker in term for marker in modern_markers):
        env["COLORTERM"] = "truecolor"
        return True
    return False


def query_terminal_background(
    timeout: float = 0.8,
    *,
    post_da1_grace: float = 0.35,
    post_osc_grace: float = 0.08,
    in_fd: int | None = None,
    out_fd: int | None = None,
) -> tuple[int, int, int] | None:
    """Query the terminal emulator's current background RGB color via OSC 11.

    Sends OSC 11 followed by a Primary Device Attributes (DA1) sentinel
    (`\\x1b[c`). Some terminals and multiplexers (e.g. tmux, xterm.js/Termius)
    reply to DA1 *before* answering OSC 11 asynchronously, so we wait for BOTH
    replies (with bounded grace windows once one arrives) to guarantee all
    response bytes are drained before Textual takes over stdin.

    Must be called before the TUI framework takes over stdin/stdout.
    """
    fd_in = sys.stdin.fileno() if in_fd is None else in_fd
    fd_out = sys.stdout.fileno() if out_fd is None else out_fd
    if not (os.isatty(fd_in) and os.isatty(fd_out)):
        return None

    try:
        import termios
        import tty
    except ImportError:
        return None

    try:
        old_attrs = termios.tcgetattr(fd_in)
    except termios.error:
        return None

    buf = ""
    has_osc11 = False
    has_da1 = False
    try:
        tty.setraw(fd_in, termios.TCSANOW)
        os.write(fd_out, b"\x1b]11;?\x07\x1b[c")
        deadline = time.monotonic() + timeout

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            ready, _, _ = select.select([fd_in], [], [], remaining)
            if not ready:
                break
            chunk = os.read(fd_in, 256).decode("ascii", errors="ignore")
            if not chunk:
                break
            buf += chunk

            now = time.monotonic()
            if not has_osc11 and _OSC11_RE.search(buf):
                has_osc11 = True
                if not has_da1:
                    deadline = min(deadline, now + post_osc_grace)
            if not has_da1 and _DA1_RE.search(buf):
                has_da1 = True
                if not has_osc11:
                    deadline = min(deadline, now + post_da1_grace)
            if has_osc11 and has_da1:
                break
    except OSError:
        return None
    finally:
        try:
            termios.tcsetattr(fd_in, termios.TCSANOW, old_attrs)
        except termios.error:
            pass

    return parse_osc11_response(buf)
