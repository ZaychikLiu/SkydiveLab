"""Local, paced PCM recognition with onset cancellation before transcription."""

import asyncio
from collections import deque
import re
import sys
import wave

import numpy as np

RATE = 16000
BLOCK = 320
BYTES = BLOCK * 2


def intent(text):
    text = text.strip(" .?!\n\t")
    if not re.fullmatch(r"(?:find|show|open) [a-zA-Z ]{2,90}", text, re.I):
        return None
    if re.search(
        r"\b(stop|cancel|wait|pause|never|no|not|don't|abort|ignore|quit)\b", text, re.I
    ):
        return None
    return text


class Whisper:
    def __init__(self):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            "base.en",
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            local_files_only=True,
        )

    def decode(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        segments, _ = self.model.transcribe(
            samples,
            language="en",
            beam_size=1,
            temperature=0,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments)

    async def __call__(self, pcm):
        return await asyncio.to_thread(self.decode, pcm)


class Voice:
    def __init__(self, commands, recognize, report=lambda *args: None, *, early=True):
        self.commands = commands
        self.recognize = recognize
        self.report = report
        self.early = early
        self.history = deque(maxlen=9)
        self.voiced = self.quiet = 0
        self.frames = None
        self.version = 0
        self.segment = 0
        self.pending = None
        self.too_long = False

    def withdraw(self):
        self.commands.withdraw()
        self.version = self.commands.stream.epoch
        self.report("withdraw", self.segment, self.version)

    def push(self, block):
        if len(block) != BYTES:
            raise ValueError("expected 20 ms of signed mono PCM")
        if self.commands.stream.stopped.is_set():
            return
        x = np.frombuffer(block, dtype="<i2").astype(np.float32)
        loud = np.mean(x * x) > 240**2
        self.history.append(block)
        if self.frames is None:
            self.voiced = self.voiced + 1 if loud else 0
            if self.voiced < 2:
                return
            self.segment += 1
            self.report("onset", self.segment, None)
            if self.early:
                self.withdraw()
            else:
                self.version = self.commands.stream.epoch
            self.frames = list(self.history)
            self.quiet = 0
            self.too_long = False
            return
        if len(self.frames) < 400:
            self.frames.append(block)
        else:
            self.too_long = True
        self.voiced += int(loud)
        self.quiet = 0 if loud else self.quiet + 1
        if self.quiet < 20:
            return
        self.report("endpoint", self.segment, None)
        if self.too_long or self.voiced < 5:
            if not self.early and self.version == self.commands.stream.epoch:
                self.withdraw()
            self.report("reject", self.segment, None)
        else:
            self.pending = (self.segment, self.version, b"".join(self.frames))
        self.frames = None
        self.history.clear()
        self.voiced = 0

    async def process(self):
        while True:
            if self.pending is None:
                await self.wake.wait()
                self.wake.clear()
                if self.done and self.pending is None:
                    return
                continue
            n, version, pcm = self.pending
            self.pending = None
            text = await self.recognize(pcm)
            stream = self.commands.stream
            if stream.stopped.is_set() or stream.epoch != version or n != self.segment:
                self.report("stale", n, None)
                continue
            if not self.early:
                self.withdraw()
            goal = intent(text)
            if goal:
                self.commands.publish(goal)
            self.report("goal" if goal else "reject", n, goal)

    async def run(self, blocks):
        self.wake = asyncio.Event()
        self.done = False
        decode = asyncio.create_task(self.process())
        try:
            async for block in blocks:
                if decode.done():
                    decode.result()
                self.push(block)
                if self.pending is not None:
                    self.wake.set()
            if self.frames is not None:
                self.report("truncated", self.segment, None)
            self.done = True
            self.wake.set()
            await decode
        finally:
            decode.cancel()
            await asyncio.gather(decode, return_exceptions=True)


async def paced(data):
    loop = asyncio.get_running_loop()
    start = loop.time()
    for i in range(0, len(data), BYTES):
        await asyncio.sleep(max(0, start + (i + BYTES) / (RATE * 2) - loop.time()))
        yield data[i : i + BYTES].ljust(BYTES, b"\0")


async def blocks(path):
    if path == "-":
        reader = asyncio.StreamReader()
        transport, _ = await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer
        )
        try:
            while True:
                try:
                    yield await reader.readexactly(BYTES)
                except asyncio.IncompleteReadError:
                    return
        finally:
            transport.close()
    else:
        with wave.open(path, "rb") as f:
            if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (
                1,
                RATE,
                2,
            ) or f.getnframes() > RATE * 600:
                raise ValueError("expected mono 16 kHz 16-bit WAV up to 10 minutes")
            async for block in paced(f.readframes(f.getnframes()) + bytes(BYTES * 21)):
                yield block


async def listen(commands, path):
    recognizer = await asyncio.to_thread(Whisper)
    await Voice(commands, recognizer).run(blocks(path))
