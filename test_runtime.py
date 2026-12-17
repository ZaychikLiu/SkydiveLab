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
