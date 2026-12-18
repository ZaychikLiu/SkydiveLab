import asyncio
import unittest
import numpy as np

from realtime import CommandInput
from runtime import Stream
from speech import Voice, intent, BLOCK


LOUD = np.full(BLOCK, 1500, dtype="<i2").tobytes()
QUIET = bytes(BLOCK * 2)
WORD = [LOUD] * 8 + [QUIET] * 20


async def replay(blocks):
    for block in blocks:
        yield block
        await asyncio.sleep(0)


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stream = Stream(None)
        self.c = CommandInput(self.stream)

    async def test_onset_preempts_before_decode(self):
        self.c.feed(b"Find music\n")
        v = Voice(self.c, None)
        v.push(LOUD)
        self.assertEqual(self.stream.epoch, 1)
        v.push(LOUD)
        self.assertEqual(self.stream.epoch, 2)
        self.assertTrue(self.c.queue.empty())
        self.assertTrue(self.c.idle.is_set())

    async def test_stale(self):
        entered = asyncio.Event()
        release = asyncio.Event()
        events = []

        async def recognize(data):
            if not entered.is_set():
                entered.set()
                await release.wait()
                return "Open albums"
            return "Find train journeys."

        async def audio():
            for b in WORD:
                yield b
            await entered.wait()
            for b in WORD:
                yield b
            release.set()

        await Voice(self.c, recognize, lambda *x: events.append(x)).run(audio())
        self.assertIn(("stale", 1, None), events)
        self.assertEqual(self.c.queue.get_nowait(), (2, "Find train journeys"))

    async def test_stop_during_decode(self):
        async def delayed(data):
            self.c.feed(b"stop\n")
            return "Find poetry"

        await Voice(self.c, delayed).run(replay(WORD))
        self.assertTrue(self.c.queue.empty())

    async def test_reject_short_long_truncated(self):
        for seq in (
            [LOUD] * 3 + [QUIET] * 20,
            [LOUD] * 421 + [QUIET] * 20,
            [LOUD] * 10,
        ):
            self.c.feed(b"Find music\n")
            await Voice(self.c, None).run(replay(seq))
            self.assertTrue(self.c.queue.empty())

    async def test_partial_text_never_survives_voice(self):
        self.c.feed(b"Find")
        v = Voice(self.c, None)
        v.push(LOUD)
        v.push(LOUD)
        self.assertTrue(self.c.queue.empty())

    def test_grammar(self):
        for line in (
            "Stop",
            "Find a train, no",
            "Open X. Open Y",
            "Open albums then stop",
            "Open albums\nClick books",
            "Find no hotels",
        ):
            self.assertIsNone(intent(line))
        self.assertEqual(intent("Find train journeys."), "Find train journeys")
