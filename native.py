"""Only controls the bundled AppKit helper, via a private subprocess pipe."""

import asyncio, base64, io, json, hashlib
from PIL import Image
from runtime import Stream


class AppKit:
    def __init__(self, process):
        self.process = process
        self.lock = asyncio.Lock()

    async def send(self, op, **kwargs):
        async with self.lock:
            self.process.stdin.write(json.dumps(dict(op=op, **kwargs)).encode() + b"\n")
            await self.process.stdin.drain()
            response = json.loads(
                await asyncio.wait_for(self.process.stdout.readline(), 5)
            )
            if response.get("error"):
                raise RuntimeError("native command rejected")
            return response

    async def screenshot(self, timeout):
        reply = await self.send("capture")
        data = base64.b64decode(reply["png"], validate=True)
        return data


class NativeStream(Stream):
    async def dispatch(self, frame, x, y):
        with Image.open(io.BytesIO(frame.png)) as im:
            w, h = im.size
        reply = await self.page.send(
            "click", x=x / w, y=y / h, digest=hashlib.sha256(frame.png).hexdigest()
        )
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
        except asyncio.TimeoutError:
            p.kill()
            await p.wait()
