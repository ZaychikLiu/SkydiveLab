"""Pixel-only controls for an isolated Chromium tab. No OS input hooks."""

import asyncio
import base64
import io
import json
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image

clock = time.monotonic


@dataclass(frozen=True)
class Frame:
    seq: int
    started: float
    png: bytes
    revision: int = 0

    def differs(self, other):
        return self.revision != other.revision or self.png != other.png

    @property
    def image(self):
        return Image.open(io.BytesIO(self.png)).convert("RGB")


class Stream:
    drain_dispatch = True

    def __init__(self, page):
        self.page = page
        self.observer = None
        self.latest = None
        self.seq = 0
        self.lock = asyncio.Lock()
        self.updated = asyncio.Condition()
        self.epoch = 0
        self.stopped = asyncio.Event()

    async def grab(self):
        return await self._capture(self.observer or self.page)

    async def confirm(self):
        # A cached or remote observation must not also authorize its own click.
        if self.observer is not None:
            return await self._capture(self.page)
        return await self.grab()

    async def _capture(self, reader):
        async with self.lock:
            start = clock()
            data = await reader.screenshot(timeout=3000)
            self.seq += 1
            previous = self.latest
            revision = (
                0 if previous is None else previous.revision + (previous.png != data)
            )
            self.latest = Frame(self.seq, start, data, revision)
            async with self.updated:
                self.updated.notify_all()
            return self.latest

    async def changed_since(self, frame):
        async with self.updated:
            await self.updated.wait_for(
                lambda: (
                    self.latest is not None
                    and self.latest.seq > frame.seq
                    and self.latest.differs(frame)
                )
            )

    async def pump(self, fps=30):
        while not self.stopped.is_set():
            frame = await self.grab()
            await asyncio.sleep(max(0, 1 / fps - (clock() - frame.started)))

    def stop(self):
        self.epoch += 1
        self.stopped.set()

    async def commit(self, frame, point, epoch, guard=True, ttl=1.5, whole=False):
        if self.stopped.is_set() or self.epoch != epoch:
            return "stopped"
        x, y = point
        w, h = frame.image.size
        if not (0 <= x < w and 0 <= y < h):
            return "outside"
        if guard:
            current = self.latest
            if (
                whole
                or self.observer is not None
                or current is None
                or current.started <= frame.started
                or clock() - current.started > 0.06
            ):
                current = await self.confirm()
            if current.image.size != (w, h):
                return "resize"
            if (whole or self.observer is not None) and frame.differs(current):
                return "changed"
            area = (max(0, x - 70), max(0, y - 28), min(w, x + 70), min(h, y + 28))
            if frame.image.crop(area).tobytes() != current.image.crop(area).tobytes():
                return "changed"
        if clock() - frame.started > ttl:
            return "expired"
        if self.stopped.is_set() or self.epoch != epoch:
            return "stopped"
        if not self.drain_dispatch:
            return await self.dispatch(frame, x, y)
        started = False

        async def send():
            nonlocal started
            if self.stopped.is_set() or self.epoch != epoch:
                return "stopped"
            if clock() - frame.started > ttl:
                return "expired"
            started = True
            return await self.dispatch(frame, x, y)

        # An in-flight browser click may already have changed the page. Drain
        # its receipt before the next planner can reuse this tab.
        pending = asyncio.create_task(send())
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            if not started:
                pending.cancel()
            try:
                await asyncio.wait_for(pending, 3)
            except asyncio.CancelledError:
                if started:
                    self.stop()
            except Exception:
                self.stop()
            raise

    async def dispatch(self, frame, x, y):
        await self.page.mouse.click(x, y)
        return "sent"


def beacon(frame):
    a = np.asarray(frame.image)
    y, x = np.where((a[:, :, 1] > 175) & (a[:, :, 0] < 60) & (a[:, :, 2] < 155))
    if len(x) < 40:
        return None
    return int(np.median(x)), int(np.median(y))


class Worker:
    """One JSON response per line. Stop the process on protocol loss."""

    async def open(self, *cmd):
        self.command = cmd
        self.p = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
        )
        return self

    async def ask(self, frame, goal=None):
        data = base64.b64encode(frame.png)
        if goal is not None:
            data = json.dumps(
                dict(goal=goal, png=data.decode(), seq=frame.seq)
            ).encode()
        self.p.stdin.write(data + b"\n")
        await self.p.stdin.drain()
        return json.loads(await asyncio.wait_for(self.p.stdout.readline(), 120))

    async def locate(self, frame, label):
        hits = await self.ask(frame)
        matches = [h for h in hits if h["text"].casefold() == label.casefold()]
        if len(matches) == 1:
            box = matches[0]
            w, h = frame.image.size
            return int(w * (box["x"] + box["w"] / 2)), int(
                h * (box["y"] + box["h"] / 2)
            )

    async def close(self):
        if self.p.returncode is None:
            self.p.terminate()
        await self.p.wait()


async def isolated(run, headed=False, channel="chrome"):
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            channel=None if channel == "chromium" else channel, headless=not headed
        )
        try:
            ctx = await browser.new_context(
                viewport={"width": 640, "height": 384},
                offline=True,
                service_workers="block",
            )
            page = await ctx.new_page()
            await page.expose_function("haltAgent", lambda: stream.stop())
            stream = Stream(page)
            await run(page, stream)
        finally:
            await browser.close()
