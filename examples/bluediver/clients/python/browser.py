"""A web browser for :class:`bluediver_client.BlueDiverClient` to drive.

:class:`BrowserComputer` opens Chromium in its own window with an empty
profile: no cookies, no accounts, no saved passwords. The model sees the page
and nothing else on this machine, and it acts on the page through the
browser's own interface, not through your pointer and keyboard, so no desktop
permission is needed and you can go on working. Needs the ``browser`` extra,
and once ``playwright install chromium``.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
import time
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import numpy as np

from bluediver_client import normalize_keys

#: After an action, how long to wait for the page to draw what it did. A page
#: that does not change draws nothing, and then the last picture is still true.
REPAINT_S = 0.05
KEYS = {
    "cmd": "Meta", "ctrl": "Control", "alt": "Alt", "shift": "Shift", "return": "Enter", "escape": "Escape",
    "esc": "Escape", "tab": "Tab", "space": "Space", "backspace": "Backspace", "delete": "Backspace",
    "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight", "home": "Home", "end": "End",
    "pageup": "PageUp", "pagedown": "PageDown", **{f"f{n}": f"F{n}" for n in range(1, 13)},
}

_NAME = """([x, y]) => {
  let node = document.elementFromPoint(x, y);
  while (node && node.shadowRoot && node.shadowRoot.elementFromPoint(x, y) !== node)
    node = node.shadowRoot.elementFromPoint(x, y);
  const control = node && node.closest('button, a, summary, label, input, [role], [aria-label], [onclick]');
  if (!control) return null;
  const name = control.getAttribute('aria-label') || (control.type !== 'password' && control.value)
    || control.innerText || control.title || control.alt || '';
  return String(name).trim().slice(0, 200) || null;
}"""
#: Resolves once the page has drawn what the action did. A hidden page draws nothing.
_PAINTED = """() => new Promise(done => {
  requestAnimationFrame(() => requestAnimationFrame(done)); setTimeout(done, 100);
})"""
_SECRET = """() => {
  let node = document.activeElement;
  while (node && node.shadowRoot && node.shadowRoot.activeElement) node = node.shadowRoot.activeElement;
  return !!node && node.type === 'password';
}"""


class BrowserComputer:
    """One page in a browser of its own.

    Args:
        url: The page to open.
        width: Width of the page. The default size is the one FlashCUA reads
            without resizing.
        height: Height of the page.
        headless: Open no window.
        record: A folder to keep every picture of the page in, with
            ``frames.jsonl`` giving the time of each, to make a video from.
        channel: An installed browser to use, such as ``chrome``.

    Attributes:
        actions: Every action carried out, as ``(time.monotonic, action)``.
    """

    def __init__(
        self, url: str, *, width: int = 1280, height: int = 736, headless: bool = False,
        record: Path | None = None, channel: str | None = None,
    ) -> None:
        self.width, self.height = width, height
        self.actions: list[tuple[float, dict[str, Any]]] = []
        self._record, self._index, self._count = record, None, 0
        if record is not None:
            record.mkdir(parents=True, exist_ok=True)
            self._index = (record / "frames.jsonl").open("w", buffering=1)
        self._jpeg = b""
        self._drawn_at = 0.0
        self._decoded: tuple[bytes, np.ndarray] | None = None
        self._drawn = threading.Condition()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._do(self._open(url, headless, channel), 60)
        with self._drawn:
            if not self._drawn.wait_for(lambda: self._jpeg, 20):
                raise RuntimeError("The browser drew nothing")

    # -- the page -------------------------------------------------------------------

    def _do(self, work: Coroutine[Any, Any, Any], timeout: float = 10) -> Any:
        return asyncio.run_coroutine_threadsafe(work, self._loop).result(timeout)

    async def _open(self, url: str, headless: bool, channel: str | None) -> None:
        from playwright.async_api import async_playwright

        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(headless=headless, channel=channel)
        context = await self._browser.new_context(viewport={"width": self.width, "height": self.height})
        context.on("page", self._follow)
        await self._show(await context.new_page())
        await self.page.goto(url, wait_until="domcontentloaded")

    def _follow(self, page: Any) -> None:
        # A link that opens a new tab takes the model with it.
        if getattr(self, "page", None) is not None:
            self._following = self._loop.create_task(self._show(page))

    async def _show(self, page: Any) -> None:
        self.page = page
        self._cdp = await page.context.new_cdp_session(page)
        self._cdp.on("Page.screencastFrame", lambda frame, cdp=self._cdp: self._on_frame(frame, cdp))
        await self._cdp.send("Page.startScreencast", {
            "format": "jpeg", "quality": 90, "maxWidth": self.width, "maxHeight": self.height, "everyNthFrame": 1})

    def _on_frame(self, frame: dict[str, Any], cdp: Any) -> None:
        self._acknowledged = self._loop.create_task(cdp.send("Page.screencastFrameAck", {"sessionId": frame["sessionId"]}))
        now = time.monotonic()
        jpeg = base64.b64decode(frame["data"])
        with self._drawn:
            self._jpeg, self._drawn_at = jpeg, frame["metadata"].get("timestamp") or time.time()
            self._drawn.notify_all()
        if self._record is not None:
            name = f"{self._count:06d}.jpg"
            (self._record / name).write_bytes(jpeg)
            self._index.write(json.dumps({"file": name, "at": now}) + "\n")
            self._count += 1

    def evaluate(self, script: str, argument: Any = None) -> Any:
        """Run JavaScript in the page, for a test that checks what was really done."""
        return self._do(self.page.evaluate(script, argument))

    def close(self) -> None:
        """Close the browser and forget its profile."""
        async def end() -> None:
            await self._browser.close()
            await self._playwright.stop()

        self._do(end(), 20)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)
        if self._index is not None:
            self._index.close()

    # -- what the client asks for ---------------------------------------------------

    def grab(self) -> np.ndarray:
        from PIL import Image

        jpeg = self._jpeg
        if self._decoded is None or self._decoded[0] is not jpeg:
            image = Image.open(io.BytesIO(jpeg)).convert("RGB")
            if image.size != (self.width, self.height):
                image = image.resize((self.width, self.height), Image.Resampling.BILINEAR)
            self._decoded = (jpeg, np.asarray(image))
        return self._decoded[1]

    def act(self, action: dict[str, Any]) -> None:
        self.actions.append((time.monotonic(), action))
        self._do(self._act(action), 60)
        acted_at = time.time()
        try:
            self._do(self.page.evaluate(_PAINTED), 1)
        except Exception:
            # The action opened another page. Its first picture is on the way.
            pass
        with self._drawn:
            self._drawn.wait_for(lambda: self._drawn_at >= acted_at, REPAINT_S)

    async def _act(self, action: dict[str, Any]) -> None:
        kind, page = action["kind"], self.page
        if kind in ("type", "key") and await page.evaluate(_SECRET):
            raise PermissionError("A password field has the keyboard")
        if kind == "click":
            await page.mouse.click(
                *self._point(action["x"], action["y"]), button=action.get("button", "left"),
                click_count=int(action.get("count", 1)))
        elif kind == "move":
            await page.mouse.move(*self._point(action["x"], action["y"]))
        elif kind == "drag":
            await page.mouse.move(*self._point(action["x"], action["y"]))
            await page.mouse.down()
            await page.mouse.move(*self._point(action["x2"], action["y2"]), steps=8)
            await page.mouse.up()
        elif kind == "scroll":
            await page.mouse.move(*self._point(action["x"], action["y"]))
            await page.mouse.wheel(action["dx"] * 100, -action["dy"] * 100)
        elif kind == "type":
            await page.keyboard.insert_text(action["text"])
        elif kind == "key":
            parts = normalize_keys(action["keys"]).split("+")
            await page.keyboard.press("+".join(KEYS.get(part, part) for part in parts))

    def control_name(self, x: int, y: int) -> str | None:
        """What the page itself calls the control at a point. Frames of other sites are not read."""
        try:
            return self.evaluate(_NAME, list(self._point(x, y)))
        except Exception:
            # The page is going away; a click on it is judged by its label alone.
            return None

    def disturbed(self) -> bool:
        return False

    def context(self) -> dict[str, str]:
        return {"app": "Browser", "window": self.page.url[:200]}

    def release(self) -> None:
        pass

    def _point(self, x: int, y: int) -> tuple[float, float]:
        return min(self.width - 1, x / 1000 * self.width), min(self.height - 1, y / 1000 * self.height)
