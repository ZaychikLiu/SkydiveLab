"""Cancellation boundaries on the AppKit helper's ordered JSON pipe."""

import asyncio
import io
import json
import unittest
from types import SimpleNamespace

from PIL import Image

from native import AppKit, NativeStream
from runtime import Frame, clock


class NativeCancel(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.writes = asyncio.Queue()
        self.stdout = asyncio.StreamReader()
        self.drained = asyncio.Event()
        stdin = SimpleNamespace(write=self.writes.put_nowait, drain=self.drained.wait)
        self.page = AppKit(SimpleNamespace(stdin=stdin, stdout=self.stdout))
        self.stream = NativeStream(self.page)
        buf = io.BytesIO()
        Image.new("RGB", (10, 10)).save(buf, format="PNG")
        self.frame = Frame(1, clock(), buf.getvalue())

    def click(self):
        return asyncio.create_task(
            self.stream.commit(self.frame, (5, 5), self.stream.epoch, guard=False)
        )

    async def written(self):
        return json.loads(await asyncio.wait_for(self.writes.get(), 1))["op"]

    async def test_epoch_change_while_queued(self):
        async with self.page.lock:
            click = self.click()
            await asyncio.sleep(0)
            self.assertFalse(click.done())
            self.stream.epoch += 1
        self.assertEqual(await asyncio.wait_for(click, 1), "stopped")
        self.assertTrue(self.writes.empty())
        self.assertFalse(self.page.lock.locked())

    async def test_cancel_before_write(self):
        async with self.page.lock:
            click = self.click()
            await asyncio.sleep(0)
            click.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await click
            self.assertTrue(self.page.lock.locked())
        self.assertTrue(self.writes.empty())

    async def test_cancel_after_write(self):
        click = self.click()
        self.assertEqual(await self.written(), "click")
        click.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await click
        next_request = asyncio.create_task(self.page.send("capture"))
        await asyncio.sleep(0)
        self.assertTrue(self.writes.empty())
        self.drained.set()
        self.stdout.feed_data(b'{"ok":true}\n')
        self.assertEqual(await self.written(), "capture")
        self.stdout.feed_data(b'{"png":"new"}\n')
        self.assertEqual(await asyncio.wait_for(next_request, 1), {"png": "new"})

    async def test_lost_response_blocks_reuse(self):
        self.drained.set()
        click = self.click()
        self.assertEqual(await self.written(), "click")
        self.stdout.feed_data(b"not JSON\n")
        with self.assertRaises(ValueError):
            await click
        with self.assertRaisesRegex(RuntimeError, "out of sync"):
            await self.page.send("capture")
        self.assertTrue(self.writes.empty())
