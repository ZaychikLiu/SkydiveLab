"""Only controls the bundled AppKit helper, via a private subprocess pipe."""

import asyncio
import base64
import hashlib
import io
import json

from PIL import Image

from runtime import Stream


class AppKit:
    def __init__(self, process):
        self.process = process
        self.lock = asyncio.Lock()
        self._pending = None
        self._broken = False

    async def _reply(self):
        await self.process.stdin.drain()
        response = json.loads(await self.process.stdout.readline())
        if not isinstance(response, dict):
            raise TypeError("invalid native response")
        return response

    def _finished(self, task):
        # The pipe has no request IDs. Losing a reply makes reuse unsafe.
        self._broken = task.cancelled() or task.exception() is not None
        self._pending = None
        self.lock.release()

    async def send(self, op, *, still_valid=None, **kwargs):
        payload = json.dumps({"op": op, **kwargs}).encode() + b"\n"
        await self.lock.acquire()
        try:
            if self._broken:
                raise RuntimeError("native pipe out of sync")
            if still_valid is not None and not still_valid():
                return None
            # No await between the final validity check and writing the command.
            self.process.stdin.write(payload)
            pending = asyncio.create_task(asyncio.wait_for(self._reply(), 5))
            self._pending = pending
            pending.add_done_callback(self._finished)
        finally:
            if self._pending is None:
                self.lock.release()
        # Cancellation can stop the caller, but cannot undo a sent command.
        # The reply task owns the lock until it consumes exactly one line.
        response = await asyncio.shield(pending)
        if response.get("error"):
            raise RuntimeError("native command rejected")
        return response

    async def screenshot(self, timeout):
        reply = await self.send("capture")
        data = base64.b64decode(reply["png"], validate=True)
        return data


class NativeStream(Stream):
    # AppKit.send owns cancellation around its pipe write.
    drain_dispatch = False

    async def dispatch(self, frame, x, y):
        # Stream.commit verifies its epoch immediately before calling dispatch.
        epoch = self.epoch
        with Image.open(io.BytesIO(frame.png)) as im:
            w, h = im.size
        reply = await self.page.send(
            "click",
            still_valid=lambda: self.epoch == epoch and not self.stopped.is_set(),
            x=x / w,
            y=y / h,
            digest=hashlib.sha256(frame.png).hexdigest(),
        )
        if reply is None:
            return "stopped"
        if reply.get("changed") is True:
            return "changed"
        return "sent" if reply.get("ok") is True else "rejected"


async def isolated_native(run, binary, *, show=False):
    p = await asyncio.create_subprocess_exec(
        binary,
        *(["--show"] if show else []),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        limit=4 * 1024 * 1024,
    )
    page = AppKit(p)
    try:
        stream = NativeStream(page)

        async def watch_exit():
            await p.wait()
            stream.stop()

        watcher = asyncio.create_task(watch_exit())
        try:
            await run(page, stream)
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
    finally:
        p.stdin.close()
        try:
            await asyncio.wait_for(p.wait(), 3)
        except TimeoutError:
            p.kill()
            await p.wait()
