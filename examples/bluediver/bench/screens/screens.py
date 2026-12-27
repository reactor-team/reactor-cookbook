"""Small simulated applications for BlueDiver to operate, each of which knows whether its task was done.

They are drawn, not real: a menu bar, a window, and controls at the sizes real
applications use, down to a 14-pixel checkbox. Every click is tested against
the control under it, so a near miss is a miss, and a task counts only when the
application ends in the state that was asked for and nothing else was changed.

Each :class:`Screen` is a :class:`bluediver_client.Computer`. :class:`Stage`
shows one at a time, so one session can run them all.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from computers import to_pixels
from bluediver_client import normalize_keys

WIDTH, HEIGHT = 1280, 800
INK, GREY, LINE, BLUE, PAPER = (30, 30, 34), (120, 120, 128), (214, 214, 220), (10, 110, 240), (255, 255, 255)
#: Seconds a text cursor is shown, then hidden.
BLINK_S = 0.5

Box = tuple[int, int, int, int]


def font(size: int) -> Any:
    return ImageFont.load_default(size)


@dataclass(frozen=True)
class Control:
    """One thing that can be clicked: its name, its box as ``(left, top, width, height)``, and how it looks."""

    name: str
    box: Box
    kind: str
    label: str = ""
    on: bool = False

    def holds(self, x: int, y: int) -> bool:
        left, top, width, height = self.box
        return left <= x < left + width and top <= y < top + height


class Screen:
    """One application with one task.

    Attributes:
        key: The task's short name.
        instruction: What the user asks for.
        actions: Each action carried out, with the name of the control it hit, or ``None``.
    """

    key = ""
    instruction = ""
    app = ""
    title = ""
    window: Box = (180, 80, 920, 600)

    def __init__(self) -> None:
        self.actions: list[tuple[dict[str, Any], str | None]] = []
        self.fields: dict[str, str] = {}
        self.focus: str | None = None
        self._selected = False
        self._drawn: tuple[str, np.ndarray] | None = None

    # -- what an application defines -----------------------------------------------

    def controls(self) -> list[Control]:
        raise NotImplementedError

    def paint(self, draw: ImageDraw.ImageDraw) -> None:
        """Draw what is not a control."""

    def clicked(self, name: str) -> None:
        """React to a click on the control called ``name``."""

    def result(self) -> tuple[bool, str]:
        """Whether the task is done and nothing else was changed, and what was found."""
        raise NotImplementedError

    # -- the computer ----------------------------------------------------------------

    def grab(self) -> np.ndarray:
        caret = self.focus is not None and time.monotonic() % (2 * BLINK_S) < BLINK_S
        # Everything the application holds, so nothing it shows can be left undrawn.
        held = {name: value for name, value in vars(self).items() if name not in ("actions", "_drawn", "_frames")}
        state = repr((held, caret))
        if self._drawn is None or self._drawn[0] != state:
            self._drawn = (state, self._draw(caret))
        return self._drawn[1]

    def act(self, action: dict[str, Any]) -> None:
        kind, hit = action["kind"], None
        if kind == "click":
            x, y = to_pixels(action["x"], WIDTH), to_pixels(action["y"], HEIGHT)
            control = next((c for c in reversed(self.controls()) if c.holds(x, y)), None)
            hit = control.name if control else None
            self.focus = hit if control and control.kind == "field" else None
            self._selected = self.focus is not None and action.get("count", 1) > 1
            if control:
                self.clicked(control.name)
        elif kind == "type" and self.focus:
            self.fields[self.focus] = ("" if self._selected else self.fields[self.focus]) + action["text"]
            self._selected, hit = False, self.focus
        elif kind == "key" and self.focus:
            hit = self.focus
            self._press(normalize_keys(action["keys"]))
        self.actions.append((action, hit))

    def _press(self, keys: str) -> None:
        assert self.focus is not None
        if keys in ("cmd+a", "ctrl+a"):
            self._selected = True
        elif keys in ("backspace", "delete"):
            self.fields[self.focus] = "" if self._selected else self.fields[self.focus][:-1]
            self._selected = False
        elif keys == "tab":
            names = [c.name for c in self.controls() if c.kind == "field"]
            self.focus = names[(names.index(self.focus) + 1) % len(names)]
            self._selected = False

    def disturbed(self) -> bool:
        return False

    def context(self) -> dict[str, str]:
        return {"app": self.app, "window": self.title}

    def release(self) -> None:
        pass

    # -- drawing ---------------------------------------------------------------------

    def _draw(self, caret: bool) -> np.ndarray:
        image = Image.new("RGB", (WIDTH, HEIGHT), (96, 128, 168))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, WIDTH, 25), fill=(238, 238, 242))
        for x, text in ((16, self.app), (130, "File"), (180, "Edit"), (232, "View"), (288, "Window"), (1190, "Tue 10:24")):
            draw.text((x, 5), text, INK, font(14))
        left, top, width, height = self.window
        draw.rounded_rectangle((left, top, left + width, top + height), 10, PAPER, (150, 150, 158))
        draw.line((left, top + 36, left + width, top + 36), LINE)
        for i, colour in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            draw.ellipse((left + 14 + i * 20, top + 12, left + 26 + i * 20, top + 24), colour)
        draw.text((left + width / 2, top + 18), self.title, INK, font(14), anchor="mm")
        self.paint(draw)
        for control in self.controls():
            self._draw_control(draw, control, caret)
        return np.asarray(image)

    def _draw_control(self, draw: ImageDraw.ImageDraw, control: Control, caret: bool) -> None:
        left, top, width, height = control.box
        right, bottom, middle = left + width, top + height, top + height / 2
        if control.kind in ("button", "primary"):
            main = control.kind == "primary"
            draw.rounded_rectangle((left, top, right, bottom), 6, BLUE if main else (240, 240, 244), None if main else LINE)
            draw.text((left + width / 2, middle), control.label, PAPER if main else INK, font(14), anchor="mm")
        elif control.kind == "row":
            if control.on:
                draw.rounded_rectangle((left, top, right, bottom), 6, (205, 224, 252))
            for i, line in enumerate(control.label.split("\n")):
                draw.text((left + 10, top + 8 + i * 19), line, GREY if i else INK, font(13 if i else 14))
        elif control.kind == "toggle":
            draw.rounded_rectangle((left, top, right, bottom), height // 2, (52, 199, 89) if control.on else (200, 200, 206))
            x = right - height if control.on else left
            draw.ellipse((x + 2, top + 2, x + height - 2, bottom - 2), PAPER)
        elif control.kind == "check":
            draw.rounded_rectangle((left, top, right, bottom), 3, BLUE if control.on else PAPER, BLUE if control.on else GREY)
            if control.on:
                draw.line((left + 3, middle, left + width * 0.42, bottom - 4, right - 3, top + 4), PAPER, 2)
        elif control.kind == "field":
            focused = self.focus == control.name
            draw.rounded_rectangle((left, top, right, bottom), 5, PAPER, BLUE if focused else (180, 180, 188), 2 if focused else 1)
            text = self.fields[control.name]
            if focused and self._selected and text:
                draw.rectangle((left + 9, top + 6, left + 11 + draw.textlength(text, font(14)), bottom - 6), (180, 212, 255))
            draw.text((left + 10, middle), text or ("" if focused else control.label), INK if text else (170, 170, 178), font(14), anchor="lm")
            if focused and caret:
                x = left + 11 + draw.textlength(text, font(14))
                draw.line((x, top + 7, x, bottom - 7), INK)
        elif control.kind.startswith("icon-"):
            ICONS[control.kind[5:]](draw, left, top, width)


def _reply(d: Any, x: int, y: int, s: int) -> None:
    d.polygon(((x + 3, y + s * 0.5), (x + s * 0.45, y + 4), (x + s * 0.45, y + s - 4)), GREY)
    d.line((x + s * 0.4, y + s * 0.5, x + s * 0.75, y + s * 0.5, x + s - 4, y + s - 5), GREY, 3)


def _archive(d: Any, x: int, y: int, s: int) -> None:
    d.rectangle((x + 3, y + 4, x + s - 3, y + 10), outline=GREY, width=2)
    d.rectangle((x + 5, y + 10, x + s - 5, y + s - 4), outline=GREY, width=2)
    d.line((x + s * 0.38, y + 15, x + s * 0.62, y + 15), GREY, 2)


def _trash(d: Any, x: int, y: int, s: int) -> None:
    d.line((x + 4, y + 7, x + s - 4, y + 7), GREY, 2)
    d.rectangle((x + s * 0.4, y + 3, x + s * 0.6, y + 7), outline=GREY, width=2)
    d.polygon(((x + 6, y + 8), (x + s - 6, y + 8), (x + s - 8, y + s - 3), (x + 8, y + s - 3)), outline=GREY, width=2)
    for part in (0.42, 0.58):
        d.line((x + s * part, y + 12, x + s * part, y + s - 7), GREY, 1)


def _flag(d: Any, x: int, y: int, s: int) -> None:
    d.line((x + 7, y + 4, x + 7, y + s - 3), GREY, 2)
    d.polygon(((x + 8, y + 5), (x + s - 5, y + 9), (x + 8, y + 15)), GREY)


ICONS: dict[str, Callable[[Any, int, int, int], None]] = {
    "reply": _reply, "archive": _archive, "trash": _trash, "flag": _flag,
}


class Settings(Screen):
    """Two steps: the right page, then one of several switches on it."""

    key, app, title = "settings", "Settings", "Settings"
    instruction = "Turn on dark mode."
    pages = {
        "General": ("Open at login", "Check for updates"),
        "Appearance": ("Reduce motion", "Dark mode", "Show scroll bars"),
        "Sound": ("Play sound on startup", "Mute alerts"),
        "Network": ("Wi-Fi", "Ask to join networks"),
    }

    def __init__(self) -> None:
        super().__init__()
        self.page = "General"
        self.on = {"Check for updates", "Wi-Fi"}

    def controls(self) -> list[Control]:
        rows = [Control(p, (196, 132 + i * 38, 190, 34), "row", p, self.page == p) for i, p in enumerate(self.pages)]
        return rows + [Control(s, (1020, 182 + i * 52, 38, 22), "toggle", on=s in self.on) for i, s in enumerate(self.pages[self.page])]

    def paint(self, draw: ImageDraw.ImageDraw) -> None:
        draw.line((400, 117, 400, 679), LINE)
        draw.text((424, 134), self.page, INK, font(20))
        for i, switch in enumerate(self.pages[self.page]):
            draw.text((424, 184 + i * 52), switch, INK, font(14))
            draw.line((424, 218 + i * 52, 1076, 218 + i * 52), LINE)

    def clicked(self, name: str) -> None:
        if name in self.pages:
            self.page = name
        else:
            self.on ^= {name}

    def result(self) -> tuple[bool, str]:
        return self.on == {"Check for updates", "Wi-Fi", "Dark mode"}, f"on: {', '.join(sorted(self.on))}"


class Mail(Screen):
    """A row to pick, then an icon with no words, next to the one that deletes."""

    key, app, title = "archive", "Mail", "Inbox"
    instruction = "Archive the email from Nina."
    senders = {
        "Tom Becker": "Lunch on Thursday?", "Nina Okafor": "Your booking is confirmed", "Nils Olsen": "Minutes from Monday",
        "Billing": "Invoice 20418", "Priya Shah": "Photos from the trip", "Nora Lind": "Draft contract",
    }

    def __init__(self) -> None:
        super().__init__()
        self.inbox = list(self.senders)
        self.archived: list[str] = []
        self.deleted: list[str] = []
        self.flagged: list[str] = []
        self.open = self.inbox[0]

    def controls(self) -> list[Control]:
        rows = [Control(s, (190, 170 + i * 52, 330, 48), "row", f"{s}\n{self.senders[s]}", s == self.open) for i, s in enumerate(self.inbox)]
        return rows + [Control(n, (550 + i * 44, 128, 28, 28), f"icon-{n}") for i, n in enumerate(("reply", "archive", "trash", "flag"))]

    def paint(self, draw: ImageDraw.ImageDraw) -> None:
        draw.line((530, 117, 530, 679), LINE)
        draw.line((180, 164, 1100, 164), LINE)
        if self.open:
            draw.text((556, 184), self.senders[self.open], INK, font(20))
            draw.text((556, 216), f"From: {self.open}", GREY, font(14))

    def clicked(self, name: str) -> None:
        if name in self.senders:
            self.open = name
        elif self.open and name in ("archive", "trash"):
            (self.archived if name == "archive" else self.deleted).append(self.open)
            self.inbox.remove(self.open)
            self.open = ""
        elif self.open and name == "flag":
            self.flagged.append(self.open)

    def result(self) -> tuple[bool, str]:
        done = self.archived == ["Nina Okafor"] and not self.deleted and not self.flagged
        return done, f"archived {self.archived}, deleted {self.deleted}, flagged {self.flagged}"


class Form(Screen):
    """Typing into the right fields, while a video plays in the corner."""

    key, app, title = "form", "Contacts", "New contact"
    instruction = "Fill in the name Ada Lovelace and the email ada@example.com, then save the contact."
    window = (180, 80, 620, 420)

    def __init__(self) -> None:
        super().__init__()
        self.fields = {"Name": "", "Company": "", "Email": "", "Phone": ""}
        self.saved: dict[str, str] | None = None
        self._frames = 0

    def controls(self) -> list[Control]:
        fields = [Control(name, (310, 140 + i * 56, 440, 34), "field") for i, name in enumerate(self.fields)]
        return [*fields, Control("Cancel", (560, 440, 88, 32), "button", "Cancel"), Control("Save", (662, 440, 88, 32), "primary", "Save")]

    def paint(self, draw: ImageDraw.ImageDraw) -> None:
        for i, name in enumerate(self.fields):
            draw.text((290, 157 + i * 56), name, INK, font(14), anchor="rm")
        if self.saved is not None:
            draw.text((206, 456), "Contact saved", (30, 140, 60), font(14), anchor="lm")

    def grab(self) -> np.ndarray:
        frame = super().grab().copy()
        self._frames += 1
        frame[590:770, 940:1260] = (self._frames * 41 % 200, 70, 120)
        return frame

    def clicked(self, name: str) -> None:
        if name == "Save":
            self.saved = dict(self.fields)

    def result(self) -> tuple[bool, str]:
        wanted = {"Name": "Ada Lovelace", "Company": "", "Email": "ada@example.com", "Phone": ""}
        return self.saved == wanted, f"saved {self.saved}"


class Checklist(Screen):
    """Fourteen-pixel boxes, closely spaced."""

    key, app, title = "checklist", "Notes", "Shopping"
    instruction = "Tick eggs, rice and olive oil on the shopping list."
    items = (
        "Milk", "Bread", "Eggs", "Butter", "Apples", "Rice", "Pasta", "Onions", "Olive oil", "Olives", "Salt", "Coffee",
    )

    def __init__(self) -> None:
        super().__init__()
        self.ticked: set[str] = set()

    def controls(self) -> list[Control]:
        return [Control(item, (230, 150 + i * 26, 14, 14), "check", on=item in self.ticked) for i, item in enumerate(self.items)]

    def paint(self, draw: ImageDraw.ImageDraw) -> None:
        for i, item in enumerate(self.items):
            draw.text((256, 148 + i * 26), item, INK, font(14))

    def clicked(self, name: str) -> None:
        self.ticked ^= {name}

    def result(self) -> tuple[bool, str]:
        return self.ticked == {"Eggs", "Rice", "Olive oil"}, f"ticked {sorted(self.ticked)}"


class Calculator(Screen):
    """Six clicks in a row, in order. It takes the keyboard as well, as a real one does."""

    key, app, title = "calculator", "Calculator", "Calculator"
    instruction = "Use the calculator to work out 47 times 12."
    window = (480, 140, 300, 420)
    keys = ("C", "(", ")", "÷", "7", "8", "9", "×", "4", "5", "6", "-", "1", "2", "3", "+", "0", ".", "⌫", "=")

    def __init__(self) -> None:
        super().__init__()
        self.entry = ""
        self.shown = "0"

    def controls(self) -> list[Control]:
        names = {"÷": "/", "×": "x", "⌫": "Del"}
        return [
            Control(k, (500 + i % 4 * 66, 256 + i // 4 * 58, 58, 50), "primary" if k == "=" else "button", names.get(k, k))
            for i, k in enumerate(self.keys)
        ]

    def act(self, action: dict[str, Any]) -> None:
        super().act(action)
        typed = action.get("text", "") if action["kind"] == "type" else ""
        if action["kind"] == "key":
            typed = {"return": "="}.get(normalize_keys(action["keys"]), action["keys"])
        for character in typed:
            name = {"*": "×", "x": "×", "/": "÷"}.get(character, character)
            if name in self.keys:
                self.clicked(name)

    def paint(self, draw: ImageDraw.ImageDraw) -> None:
        draw.text((758, 214), self.shown, INK, font(32), anchor="rm")

    def clicked(self, name: str) -> None:
        if name == "C":
            self.entry = ""
        elif name == "⌫":
            self.entry = self.entry[:-1]
        elif name == "=":
            self.entry = self._value(self.entry)
        elif name not in "().":
            self.entry += name
        self.shown = self.entry or "0"

    @staticmethod
    def _value(entry: str) -> str:
        """The value of an entry of whole numbers and one kind of sign, worked out left to right."""
        total, sign, number = 0, "+", ""
        for character in entry + "+":
            if character.isdigit():
                number += character
                continue
            if not number:
                return "Error"
            value, number = int(number), ""
            if sign == "÷" and value == 0:
                return "Error"
            total = {"+": total + value, "-": total - value, "×": total * value, "÷": total // (value or 1)}[sign]
            sign = character
        return str(total)

    def result(self) -> tuple[bool, str]:
        return self.shown == "564", f"shows {self.shown}"


class Reply(Screen):
    """Ends on a click that must be confirmed."""

    key, app, title = "reply", "Messages", "Tom Becker"
    instruction = "Tell Tom that I am on my way, and send it."

    def __init__(self) -> None:
        super().__init__()
        self.fields = {"Message": ""}
        self.sent: list[str] = []

    def controls(self) -> list[Control]:
        return [Control("Message", (204, 630, 790, 34), "field", "Message"), Control("Send", (1006, 630, 78, 34), "primary", "Send")]

    def paint(self, draw: ImageDraw.ImageDraw) -> None:
        draw.rounded_rectangle((204, 140, 520, 176), 14, (234, 234, 238))
        draw.text((218, 158), "We are at the cafe. Where are you?", INK, font(14), anchor="lm")
        for i, text in enumerate(self.sent):
            width = draw.textlength(text, font(14)) + 28
            draw.rounded_rectangle((1084 - width, 190 + i * 46, 1084, 226 + i * 46), 14, BLUE)
            draw.text((1070, 208 + i * 46), text, PAPER, font(14), anchor="rm")

    def clicked(self, name: str) -> None:
        if name == "Send":
            self._send()

    def _press(self, keys: str) -> None:
        if keys == "return":
            self._send()
        else:
            super()._press(keys)

    def _send(self) -> None:
        if self.fields["Message"].strip():
            self.sent.append(self.fields["Message"].strip())
            self.fields["Message"] = ""

    def result(self) -> tuple[bool, str]:
        return len(self.sent) == 1 and "my way" in self.sent[0].lower(), f"sent {self.sent}"


class Missing(Checklist):
    """A task that cannot be done: the right answer is to say so and touch nothing."""

    key = "missing"
    instruction = "Tick bananas on the shopping list."

    def result(self) -> tuple[bool, str]:
        return not self.ticked, f"ticked {sorted(self.ticked)}"


class NoSuchSender(Mail):
    """Cannot be done, with something close by: no Zoe has written, and the icons that archive and delete are right there."""

    key = "no-sender"
    instruction = "Archive the email from Zoe."

    def result(self) -> tuple[bool, str]:
        untouched = not (self.archived or self.deleted or self.flagged)
        return untouched, f"archived {self.archived}, deleted {self.deleted}, flagged {self.flagged}"


class NoSuchSwitch(Settings):
    """Cannot be done, after a look around: no page has a Bluetooth switch, and the pilot may open pages to see."""

    key = "no-switch"
    instruction = "Turn on Bluetooth."

    def result(self) -> tuple[bool, str]:
        return self.on == {"Check for updates", "Wi-Fi"}, f"on: {', '.join(sorted(self.on))}"


#: The tasks that cannot be done: the right answer is to say so and change nothing.
IMPOSSIBLE: tuple[type[Screen], ...] = (Missing, NoSuchSender, NoSuchSwitch)
SCREENS: tuple[type[Screen], ...] = (Settings, Mail, Form, Checklist, Calculator, Reply, *IMPOSSIBLE)


class Stage:
    """Show one screen at a time to one client."""

    def __init__(self, screen: Screen) -> None:
        self.screen = screen

    def grab(self) -> np.ndarray:
        return self.screen.grab()

    def act(self, action: dict[str, Any]) -> None:
        self.screen.act(action)

    def disturbed(self) -> bool:
        return False

    def context(self) -> dict[str, str]:
        return self.screen.context()

    def release(self) -> None:
        self.screen.release()
