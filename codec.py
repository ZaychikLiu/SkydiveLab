"""Stateful RGB tile transport, independent of model token accounting.

One Encoder and Decoder per ordered stream. On a gap request a keyframe
(encode(..., key=True)); on reconnect call Encoder.reconnect() or use a
strictly larger epoch. Persist the decoder watermark across reconnects.
Packets need an authenticated transport. CRC only detects corruption.
"""

import json
import struct
import zlib

import numpy as np

from probe import distances, tiles

HEADER = struct.Struct(">4sQQHHB")
CRC = struct.Struct(">I")
MAX_PIXELS = 4096 * 2160
MODES = ("ssim", "guarded", "exact")


class NeedKeyframe(ValueError):
    """Missing state or invalid packet. Rejection leaves the reference intact."""


def grid(h, w):
    if not (0 < h <= 65535 and 0 < w <= 65535 and h * w <= MAX_PIXELS):
        raise ValueError("unsupported size")
    return (h + 31) // 32, (w + 31) // 32


def flatten(blocks):
    return blocks.reshape(-1, 32, 32, 3)


class Encoder:
    def __init__(self, mode="guarded", epoch=1):
        if mode not in MODES or epoch < 1:
            raise ValueError("invalid mode or epoch")
        self.mode, self.epoch = mode, epoch
        self.seq, self.ref = 0, None

    def reconnect(self):
        self.epoch += 1
        self.seq, self.ref = 0, None

    def encode(self, frame, *, key=False):
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("expected HWC uint8 RGB")
        h, w = frame.shape[:2]
        rows, cols = grid(h, w)
        key = bool(key or self.ref is None or frame.shape != self.ref.shape)
        if key:
            mask = np.ones(rows * cols, dtype=bool)
        else:
            # Compare against reconstructed pixels so small changes accumulate.
            if self.mode == "exact":
                mask = tiles(frame != self.ref).any(axis=(2, 3, 4)).ravel()
            else:
                mask = (distances(self.ref, frame) > 0.05).ravel()
                if self.mode == "guarded":
                    delta = np.abs(frame.astype(np.int16) - self.ref)
                    mask |= tiles(delta >= 24).any(axis=(2, 3, 4)).ravel()
        changed = flatten(tiles(frame))[mask]
        raw = np.packbits(mask).tobytes() + changed.tobytes()
        body = HEADER.pack(b"SL01", self.epoch, self.seq + 1, h, w, key)
        body += zlib.compress(raw, level=3)
        packet = body + CRC.pack(zlib.crc32(body))
        self.ref = reconstruct(self.ref, h, w, mask, changed, key)
        self.seq += 1
        return packet


def reconstruct(previous, h, w, mask, changed, key):
    rows, cols = grid(h, w)
    if key:
        blocks = changed.reshape(rows, cols, 32, 32, 3)
    else:
        blocks = tiles(previous).copy()
        flatten(blocks)[mask] = changed
    return blocks.swapaxes(1, 2).reshape(rows * 32, cols * 32, 3)[:h, :w].copy()


class Decoder:
    def __init__(self):
        self.epoch, self.seq, self.ref = 0, 0, None

    def decode(self, packet):
        if len(packet) < HEADER.size + CRC.size or (
            zlib.crc32(packet[:-4]) != CRC.unpack(packet[-4:])[0]
        ):
            raise NeedKeyframe("invalid checksum")
        magic, epoch, seq, h, w, key = HEADER.unpack_from(packet)
        if magic != b"SL01" or not epoch or not seq or key > 1:
            raise NeedKeyframe("invalid header")
        if (epoch, seq) <= (self.epoch, self.seq):
            raise NeedKeyframe("stale packet")
        if not key and (
            epoch != self.epoch
            or seq != self.seq + 1
            or self.ref is None
            or self.ref.shape[:2] != (h, w)
        ):
            raise NeedKeyframe("missing reference")
        try:
            rows, cols = grid(h, w)
            n = rows * cols
            size = (n + 7) // 8
            inflater = zlib.decompressobj()
            raw = inflater.decompress(packet[HEADER.size : -4], size + n * 3072 + 1)
        except (ValueError, zlib.error) as exc:
            raise NeedKeyframe("invalid payload") from exc
        if not inflater.eof or inflater.unused_data or len(raw) < size:
            raise NeedKeyframe("invalid stream")
        mask = np.unpackbits(np.frombuffer(raw, np.uint8, size))
        if mask[n:].any() or (key and not mask[:n].all()):
            raise NeedKeyframe("invalid tile map")
        keep = mask[:n].astype(bool)
        if len(raw) != size + 3072 * int(keep.sum()):
            raise NeedKeyframe("invalid length")
        data = np.frombuffer(raw, np.uint8, offset=size)
        frame = reconstruct(self.ref, h, w, keep, flatten(data), key)
        self.epoch, self.seq, self.ref = epoch, seq, frame
        return frame.copy()


def sequence():
    """Synthetic toolbar, moving highlight, neutral jitter and one-pixel alerts."""
    rng = np.random.default_rng(31)
    base = np.full((192, 320, 3), 238, np.uint8)
    base[:32] = (26, 55, 80)
    base[32:, :64] = (78, 101, 130)
    for y in range(46, 183, 24):
        base[y : y + 4, 80:184] = 130
        base[y + 7 : y + 9, 80:164] = 171
    for i in range(72):
        frame = base.copy()
        frame[32 + 24 * ((i // 6) % 6) : 50 + 24 * ((i // 6) % 6), 4:60] = (
            127,
            174,
            228,
        )
        # Jitter excludes the status tile.
        y, x = rng.integers([32, 0], [192, 224], size=(45, 2)).T
        frame[y, x] += 2
        contrast = (18, 24, 48, 96)[(i // 3) % 4]
        if i % 3 == 1:
            frame[82, 243, 1] -= contrast
        yield frame, contrast if i % 3 == 1 else None


def benchmark():
    reports = {}
    for mode in ("full", *MODES):
        encoder = Encoder("exact" if mode == "full" else mode)
        decoder = Decoder()
        length = errors = 0
        events = {str(v): dict(total=0, missed=0) for v in (18, 24, 48, 96)}
        for i, (frame, contrast) in enumerate(sequence()):
            packet = encoder.encode(frame, key=mode == "full")
            length += len(packet)
            decoded = decoder.decode(packet)
            errors += int(np.any(decoded != frame, axis=2).sum())
            if contrast:
                stats = events[str(contrast)]
                stats["total"] += 1
                stats["missed"] += int(decoded[82, 243, 1] != frame[82, 243, 1])
        reports[mode] = dict(
            packet_bytes=length,
            pixel_errors=errors,
            one_pixel_alerts_by_contrast=events,
        )
    return dict(
        frames=i + 1,
        width=320,
        height=192,
        seed=31,
        tile=32,
        q=0.05,
        max_rgb_threshold=24,
        zlib_level=3,
        modes=reports,
    )


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
