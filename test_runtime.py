import io
import unittest
from unittest.mock import AsyncMock
from types import SimpleNamespace

import numpy as np
from PIL import Image

from probe import savings
from runtime import Frame, Stream, clock


def shot(seq, color):
    buf = io.BytesIO()
    Image.new("RGB", (160, 100), color).save(buf, format="PNG")
    return Frame(seq, clock(), buf.getvalue())


class Guard(unittest.IsolatedAsyncioTestCase):
    async def test_reject_before_dispatch(self):
        click = AsyncMock()
        stream = Stream(SimpleNamespace(mouse=SimpleNamespace(click=click)))
        old = shot(1, "white")
        stream.latest = shot(2, "black")
        self.assertEqual(await stream.commit(old, (50, 50), 0), "changed")
        self.assertEqual(await stream.commit(old, (-1, 0), 0), "outside")
        stream.latest = shot(3, "white")
        self.assertEqual(await stream.commit(old, (50, 50), 0, ttl=0), "expired")
        stream.stop()
        self.assertEqual(await stream.commit(old, (50, 50), 0), "stopped")
        click.assert_not_awaited()

    async def test_cancel_during_capture(self):
        click = AsyncMock()
        stream = Stream(SimpleNamespace(mouse=SimpleNamespace(click=click)))

        async def capture():
            stream.stop()
            return shot(2, "white")

        stream.grab = capture
        self.assertEqual(await stream.commit(shot(1, "white"), (30, 30), 0), "stopped")
        click.assert_not_awaited()

    def test_pairs(self):
        a = np.zeros((256, 256, 3), dtype=np.uint8)
        b = 255 - a
        self.assertEqual(savings([a, b, b], 0.05), 74)
        self.assertEqual(savings([a, b, b], 0.05, fixed=True), 0)
        self.assertEqual(savings([a, a], 0), 0)
        self.assertEqual(savings([a, a[:160]], 0.05), 0)


class TestReplan(unittest.IsolatedAsyncioTestCase):
    async def test_same_button_new_instruction(self):
        from realtime import decide

        stream = Stream(SimpleNamespace(mouse=SimpleNamespace(click=AsyncMock())))
        old = shot(1, "white")
        new = shot(2, "black")
        stream.grab = AsyncMock(side_effect=[old, new, new, new, new])
        model = SimpleNamespace(
            ask=AsyncMock(side_effect=[{"label": "Inbox"}, {"label": "Archive"}])
        )
        ocr = SimpleNamespace(locate=AsyncMock(return_value=(30, 30)))
        result = await decide(stream, ocr, model, "follow heading")
        self.assertEqual(result["events"], ["replan", "sent"])
        ocr.locate.assert_awaited_once_with(new, "Archive")
        stream.page.mouse.click.assert_awaited_once()

    async def test_superseded(self):
        from realtime import decide

        stream = Stream(SimpleNamespace(mouse=SimpleNamespace(click=AsyncMock())))
        stream.grab = AsyncMock(return_value=shot(1, "white"))

        async def pending(*args):
            stream.epoch += 1
            return {"label": "Archive"}

        result = await decide(stream, None, SimpleNamespace(ask=pending), "choose")
        self.assertEqual(result["events"], ["withdrawn"])
        stream.page.mouse.click.assert_not_awaited()

    def test_instruction_conflict(self):
        from realtime import instruction_matches

        hits = [{"text": "Open Notes"}, {"text": "Drafts"}]
        self.assertTrue(instruction_matches(hits, "Open", "Notes"))
        self.assertFalse(instruction_matches(hits, "Open", "Drafts"))
        self.assertFalse(
            instruction_matches(hits + [{"text": "Open Drafts"}], "Open", "Notes")
        )
        self.assertFalse(instruction_matches([], "Open", "Notes"))

    async def test_cancel_before_first_schedule(self):
        import asyncio
        from realtime import decide

        stream = Stream(SimpleNamespace(screenshot=AsyncMock()))
        active = asyncio.create_task(decide(stream, None, None, "click Archive"))
        stream.epoch += 1
        self.assertEqual((await active)["events"], ["withdrawn"])
        queued = await decide(stream, None, None, "click Archive", epoch=0)
        self.assertEqual(queued["events"], ["withdrawn"])
        stream.page.screenshot.assert_not_awaited()

    async def test_transient_change_during_ocr(self):
        import asyncio
        from realtime import decide

        a, b = shot(1, "white").png, shot(2, "black").png
        click = AsyncMock()
        stream = Stream(
            SimpleNamespace(
                screenshot=AsyncMock(side_effect=[a, a, b, a, a]),
                mouse=SimpleNamespace(click=click),
            )
        )

        async def locate(frame, label):
            await stream.grab()
            await stream.grab()
            await asyncio.wait_for(stream.changed_since(frame), 1)
            return (30, 30)

        result = await decide(
            stream, SimpleNamespace(locate=locate), None, "click Archive"
        )
        self.assertEqual(result["events"], ["changed"])
        click.assert_not_awaited()
