import unittest

import numpy as np

from codec import Encoder, Decoder, NeedKeyframe, MODES


class TestCodec(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((39, 67, 3), np.uint8)
        self.b = self.a.copy()
        self.b[-1, -1] = 255
        self.tx = Encoder("exact")
        self.rx = Decoder()

    def test_roundtrip(self):
        for mode in MODES:
            tx, rx = Encoder(mode), Decoder()
            for im in (self.a, self.a, self.b, self.b[:1], self.b[:, :1]):
                decoded = rx.decode(tx.encode(im))
                np.testing.assert_array_equal(decoded, im)
                decoded[:] = 33

    def test_loss_recovery(self):
        first = self.tx.encode(self.a)
        self.rx.decode(first)
        lost = self.tx.encode(self.b)
        with self.assertRaises(NeedKeyframe):
            self.rx.decode(self.tx.encode(self.b))
        np.testing.assert_array_equal(
            self.rx.decode(self.tx.encode(self.b, key=True)), self.b
        )
        for packet in (first, lost):
            with self.assertRaises(NeedKeyframe):
                self.rx.decode(packet)

    def test_reorder_and_duplicate(self):
        p1, p2 = self.tx.encode(self.a), self.tx.encode(self.b)
        with self.assertRaises(NeedKeyframe):
            self.rx.decode(p2)
        self.rx.decode(p1)
        with self.assertRaises(NeedKeyframe):
            self.rx.decode(p1)
        np.testing.assert_array_equal(self.rx.decode(p2), self.b)

    def test_reconnect(self):
        old = self.tx.encode(self.a)
        self.rx.decode(old)
        self.tx.reconnect()
        new = self.tx.encode(self.b)
        with self.assertRaises(NeedKeyframe):
            self.rx.decode(self.tx.encode(self.b))
        np.testing.assert_array_equal(self.rx.decode(new), self.b)
        with self.assertRaises(NeedKeyframe):
            self.rx.decode(old)

    def test_corruption_does_not_advance(self):
        first = self.tx.encode(self.a)
        for packet in (first[:2], first[:-1], b"X" + first[1:]):
            with self.assertRaises(NeedKeyframe):
                self.rx.decode(packet)
        self.rx.decode(first)

    def test_accumulation(self):
        tx = Encoder("guarded")
        base = self.a + 150
        self.rx.decode(tx.encode(base))
        for v in (12, 23, 24):
            b = base.copy()
            b[8, 8, 1] -= v
            decoded = self.rx.decode(tx.encode(b))
            self.assertEqual(decoded[8, 8, 1], 150 if v < 24 else 126)


if __name__ == "__main__":
    unittest.main()
