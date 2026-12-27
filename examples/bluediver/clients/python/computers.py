"""Two computers for :class:`bluediver_client.BlueDiverClient` to drive.

:class:`LocalComputer` is this machine's own desktop, through ``mss`` and
``pynput``. On macOS the terminal that runs it needs the Screen Recording and
Accessibility permissions.

:class:`SyntheticComputer` is a picture of a desktop that lives in memory: a
plain background with one red target that jumps when it is clicked. It needs
no permissions and touches nothing, so it is what the tests, the demo and the
reaction benchmark drive.
"""

from __future__ import annotations

import random
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from bluediver_client import normalize_keys

#: The longest side of the frames published, in pixels.
MAX_SIDE = 1456


def to_pixels(value: int, size: int) -> int:
    """Map a coordinate from 0 to 1000 onto ``size`` pixels, clamped to the last one."""
    return min(size - 1, max(0, round(value / 1000 * size)))


class SyntheticComputer:
    """A desktop in memory with one target to click.

    Attributes:
        actions: Every action carried out, in order.
        hits: When each click landed on the target, as ``(shown_at, hit_at)``
            in ``time.monotonic`` seconds.
    """

    def __init__(self, width: int = 1280, height: int = 800, target: int = 96, seed: int = 0) -> None:
        self.width, self.height, self.target = width, height, target
        self.actions: list[dict[str, Any]] = []
        self.hits: list[tuple[float, float]] = []
        self.released = 0
        self._random = random.Random(seed)
        self._moved_by_user = False
        self._place()

    def _place(self) -> None:
        self.left = self._random.randrange(0, self.width - self.target)
        self.top = self._random.randrange(0, self.height - self.target)
        self._shown_at = time.monotonic()

    def grab(self) -> np.ndarray:
        frame = np.full((self.height, self.width, 3), 235, np.uint8)
        frame[self.top : self.top + self.target, self.left : self.left + self.target] = (220, 30, 30)
        return frame

    def act(self, action: dict[str, Any]) -> None:
        self.actions.append(action)
        if action["kind"] != "click":
            return
        x, y = to_pixels(action["x"], self.width), to_pixels(action["y"], self.height)
        if self.left <= x < self.left + self.target and self.top <= y < self.top + self.target:
            self.hits.append((self._shown_at, time.monotonic()))
            self._place()

    def user_moves_pointer(self) -> None:
        """Pretend the user took the mouse."""
        self._moved_by_user = True

    def disturbed(self) -> bool:
        moved, self._moved_by_user = self._moved_by_user, False
        return moved

    def context(self) -> dict[str, str]:
        return {"app": "Synthetic desktop"}

    def release(self) -> None:
        self.released += 1


@dataclass(frozen=True)
class Focus:
    """An identified, non-secure control that can safely receive keyboard events."""

    identity: object
    editable: bool


def _desktop_focus() -> Focus | None:
    """Identify the actual keyboard target. Unknown or secure targets are refused."""
    if sys.platform != "darwin":
        return None

    from AppKit import NSWorkspace
    from ApplicationServices import (
        AXUIElementCopyAttributeValue, AXUIElementCreateSystemWide, AXUIElementGetPid,
        AXUIElementIsAttributeSettable, kAXErrorAttributeUnsupported,
    )

    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    # An approval typed on the terminal must not redirect the task there.
    if app is None or not app.bundleIdentifier() or app.bundleIdentifier() in {
        "com.apple.Terminal", "com.googlecode.iterm2", "com.mitchellh.ghostty",
        "dev.warp.Warp-Stable", "org.alacritty", "net.kovidgoyal.kitty",
    }:
        return None
    error, control = AXUIElementCopyAttributeValue(AXUIElementCreateSystemWide(), "AXFocusedUIElement", None)
    if error or control is None:
        return None
    error, pid = AXUIElementGetPid(control, None)
    if error or pid != app.processIdentifier():
        return None
    error, role = AXUIElementCopyAttributeValue(control, "AXRole", None)
    if error or not role or role == "AXWebArea":
        return None
    error, subrole = AXUIElementCopyAttributeValue(control, "AXSubrole", None)
    if error not in (0, kAXErrorAttributeUnsupported) or subrole == "AXSecureTextField":
        return None
    error, editable = AXUIElementIsAttributeSettable(control, "AXSelectedText", None)
    return Focus((pid, control), role in {"AXTextField", "AXComboBox", "AXTextArea"} or (not error and bool(editable)))


class LocalComputer:
    """This machine's desktop: one monitor, the real pointer and keyboard.

    Args:
        monitor: Which monitor to drive, counted from 1 as ``mss`` does.
        focus: Trusted local probe returning the active non-secure control or None.
    """

    def __init__(self, monitor: int = 1, *, focus: Callable[[], Focus | None] = _desktop_focus) -> None:
        import mss
        from pynput import keyboard, mouse

        self._focus = focus
        self._mss = mss.mss()
        self._monitor = self._mss.monitors[monitor]
        self._mouse = mouse.Controller()
        self._keyboard = keyboard.Controller()
        self._button = {"left": mouse.Button.left, "right": mouse.Button.right, "middle": mouse.Button.middle}
        self._keys = _key_names(keyboard.Key)
        self._held: list[Any] = []
        self._dragging = False
        self._left_at = self._mouse.position
        scale = min(1.0, MAX_SIDE / max(self._monitor["width"], self._monitor["height"]))
        self._size = (round(self._monitor["width"] * scale), round(self._monitor["height"] * scale))

    def grab(self) -> np.ndarray:
        from PIL import Image

        shot = self._mss.grab(self._monitor)
        image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        return np.asarray(image.resize(self._size, Image.Resampling.BILINEAR))

    def act_approved(self, action: dict[str, Any], target: object) -> None:
        if not isinstance(target, Focus) or target != self.approval_target():
            raise PermissionError("Approved target lost focus")
        self._act(action, target)

    def act(self, action: dict[str, Any]) -> None:
        self._act(action, self.approval_target() if action["kind"] in ("type", "key") else None)

    def _act(self, action: dict[str, Any], target: Focus | None) -> None:
        kind = action["kind"]
        if kind in ("type", "key"):
            if target is None or (kind == "type" and not target.editable):
                raise PermissionError("Cannot verify a safe keyboard target")
        if kind in ("click", "move", "drag", "scroll"):
            self._mouse.position = self._point(action["x"], action["y"])
        if kind == "click":
            self._mouse.click(self._button[action.get("button", "left")], action.get("count", 1))
        elif kind == "drag":
            self._dragging = True
            self._mouse.press(self._button["left"])
            time.sleep(0.05)
            self._mouse.position = self._point(action["x2"], action["y2"])
            time.sleep(0.05)
            self._mouse.release(self._button["left"])
            self._dragging = False
        elif kind == "scroll":
            self._mouse.scroll(action["dx"], action["dy"])
        elif kind == "type":
            for character in action["text"]:
                if target != self.approval_target():
                    raise PermissionError("Keyboard focus changed while typing")
                self._keyboard.type(character)
        elif kind == "key":
            chord = action["keys"]
            *names, last = normalize_keys(chord).split("+")
            if (
                any(not part.strip() for part in chord.split("+"))
                or not set(names) <= {"cmd", "ctrl", "alt", "shift"}
                or len(names) != len(set(names))
            ):
                raise ValueError("Invalid shortcut modifiers")
            modifiers, key = [self._key(name) for name in names], self._key(last)
            try:
                for modifier in modifiers:
                    self._keyboard.press(modifier)
                    self._held.append(modifier)
                if target != self.approval_target():
                    raise PermissionError("Keyboard focus changed before the shortcut")
                self._keyboard.tap(key)
            finally:
                self._release_keys()
        if kind in ("click", "move", "drag", "scroll"):
            self._left_at = self._mouse.position

    def approval_target(self) -> Focus | None:
        try:
            return self._focus()
        except Exception:
            # A failed accessibility query cannot authorize input.
            return None

    def disturbed(self) -> bool:
        position = self._mouse.position
        moved = _far(position, self._left_at)
        self._left_at = position
        return moved

    def context(self) -> dict[str, str]:
        return {}

    def release(self) -> None:
        self._release_keys()
        if self._dragging:
            self._mouse.release(self._button["left"])
            self._dragging = False

    def _release_keys(self) -> None:
        while self._held:
            self._keyboard.release(self._held.pop())

    def _point(self, x: int, y: int) -> tuple[int, int]:
        """A frame coordinate as a point on the monitor, in the units the pointer moves in."""
        return (
            self._monitor["left"] + to_pixels(x, self._monitor["width"]),
            self._monitor["top"] + to_pixels(y, self._monitor["height"]),
        )

    def _key(self, name: str) -> Any:
        if name in self._keys:
            return self._keys[name]
        if len(name) == 1:
            return name
        raise ValueError(f"unknown key {name!r}")


def _far(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Whether two pointer positions differ by more than rounding."""
    return abs(a[0] - b[0]) > 2 or abs(a[1] - b[1]) > 2


def _key_names(key: Any) -> dict[str, Any]:
    """The names an action may use for the keys that are not a single character."""
    names = {
        "cmd": key.cmd, "ctrl": key.ctrl, "alt": key.alt, "shift": key.shift,
        "return": key.enter, "escape": key.esc, "esc": key.esc, "tab": key.tab,
        "space": key.space, "backspace": key.backspace, "delete": key.delete,
        "up": key.up, "down": key.down, "left": key.left, "right": key.right,
        "home": key.home, "end": key.end, "pageup": key.page_up, "pagedown": key.page_down,
    }
    names.update({f"f{n}": getattr(key, f"f{n}") for n in range(1, 13)})
    return names


class SoundDeviceMicrophone:
    """The default input device, as mono int16 at 16 kHz. Needs the ``voice`` extra."""

    def __init__(self) -> None:
        import sounddevice

        self._chunks: list[np.ndarray] = []
        self._stream = sounddevice.InputStream(
            samplerate=16_000, channels=1, dtype="int16", callback=self._on_audio
        )
        self._stream.start()

    def _on_audio(self, data: np.ndarray, frames: int, when: Any, status: Any) -> None:
        self._chunks.append(data[:, 0].copy())

    def read(self) -> np.ndarray | None:
        chunks, self._chunks = self._chunks, []
        return np.concatenate(chunks) if chunks else None
