"""Command framing, replacement, withdrawal and fail-closed input handling."""

import asyncio
import unittest

from realtime import CommandInput
from runtime import Stream


class CommandInputTests(unittest.TestCase):
    def setUp(self):
        self.stream = Stream(None)
        self.commands = CommandInput(self.stream)

    def test_burst_keeps_latest_complete_command(self):
        c = self.commands
        self.assertIsInstance(c.queue, asyncio.Queue)
        self.assertEqual(c.queue.maxsize, 1)
        self.assertIsInstance(c.interrupt, asyncio.Event)
        self.assertFalse(c.interrupt.is_set())
        c.feed(b"click A\nclick B\n  click C \r\nclick D")
        self.assertTrue(c.interrupt.is_set())
        self.assertEqual(self.stream.epoch, 3)
        self.assertEqual(c.queue.get_nowait(), (3, "click C"))
        c.interrupt.clear()
        c.feed(b"\n")
        self.assertTrue(c.interrupt.is_set())
        self.assertEqual(c.queue.get_nowait(), (4, "click D"))

    def test_split_utf8(self):
        c = self.commands
        for byte in "  打开草稿箱  ".encode():
            c.feed(bytes([byte]))
            self.assertEqual(self.stream.epoch, 0)
            self.assertFalse(c.interrupt.is_set())
            self.assertTrue(c.queue.empty())
        c.feed(b"\n")
        self.assertEqual(c.queue.get_nowait(), (1, "打开草稿箱"))

    def test_withdraw_and_resume(self):
        c = self.commands
        for index, cancel in enumerate((b"stop\n", b"\n", b" \t\r\n"), 1):
            c.feed(b"click A\n")
            c.interrupt.clear()
            c.feed(cancel)
            self.assertTrue(c.interrupt.is_set())
            self.assertTrue(c.queue.empty())
            self.assertFalse(self.stream.stopped.is_set())
            self.assertEqual(self.stream.epoch, 2 * index)
        c.feed(b"click B\nstop\nclick C\n")
        self.assertEqual(c.queue.get_nowait(), (9, "click C"))

    def test_byte_limit_per_line(self):
        c = self.commands
        text = "测" * 2730 + "xy"
        self.assertEqual(len(text.encode()), 8192)
        c.feed(text.encode())
        self.assertFalse(self.stream.stopped.is_set())
        c.feed(b"\n")
        self.assertEqual(c.queue.get_nowait(), (1, text))
        c.feed((b"A" * 8192 + b"\n") * 2)
        self.assertEqual(c.queue.get_nowait(), (3, "A" * 8192))

    def test_terminal_conditions_clear_and_ignore(self):
        for chunks in (
            (b"quit\nclick B\n",),
            (b"partial", None),
            (b"\xff\nclick B\n",),
            (b"\xe4", b"\n"),
            (b"A" * 8192, b"B"),
            ("测".encode() * 2731 + b"\nclick B\n",),
        ):
            with self.subTest(lengths=[len(x) if x else 0 for x in chunks]):
                stream = Stream(None)
                c = CommandInput(stream)
                c.feed(b"click A\n")
                c.interrupt.clear()
                for chunk in chunks:
                    if chunk is None:
                        c.eof()
                    else:
                        c.feed(chunk)
                self.assertTrue(stream.stopped.is_set())
                self.assertTrue(c.queue.empty())
                self.assertTrue(c.interrupt.is_set())
                epoch = stream.epoch
                c.feed(b"click C\n")
                c.eof()
                self.assertTrue(c.queue.empty())
                self.assertEqual(stream.epoch, epoch)
