import unittest
from PIL import Image, ImageDraw
from moss.mini import TASKS, refined, panel
from moss.mini_score import check
import io


class MiniWoB(unittest.TestCase):
    def test_touching_buttons(self):
        img = Image.new("RGB", (160, 210), "white")
        brush = ImageDraw.Draw(img)
        for x in (0, 40):
            brush.rectangle((x, 60, x + 39, 80), fill="#efefef", outline="#767676")
        opts = refined(img)
        self.assertEqual(opts, [(0, 60, 40, 81), (40, 60, 80, 81)])
        self.assertEqual(Image.open(io.BytesIO(panel(img, opts))).size, (640, 384))

    def setUp(self):
        self.rows = [
            dict(
                task=t,
                seed=0,
                policy=p,
                done=False,
                raw=None,
                success=False,
                steps=[dict(sha="abc", boxes=[])],
            )
            for t in TASKS
            for p in ("first", "random", "model")
        ]

    def test_complete(self):
        self.assertEqual(check(self.rows, 0, 1)[TASKS[0]]["first"], 0)
        with self.assertRaises(ValueError):
            check(self.rows[:-1], 0, 1)
        with self.assertRaises(ValueError):
            check(self.rows + self.rows[:1], 0, 1)

    def test_tampering(self):
        self.rows[0]["success"] = True
        with self.assertRaisesRegex(ValueError, "reward"):
            check(self.rows, 0, 1)
        self.rows[0]["success"] = False
        self.rows[1]["steps"][0]["sha"] = "def"
        with self.assertRaisesRegex(ValueError, "observation"):
            check(self.rows, 0, 1)

    def test_replay(self):
        for row in self.rows[:3]:
            row["steps"][0].update(boxes=[[1, 2, 3, 4], [5, 6, 7, 8]])
        self.rows[2]["steps"][0].update(logits=[1, 2], action="A")
        with self.assertRaisesRegex(ValueError, "model action"):
            check(self.rows, 0, 1)

    def test_rotation(self):
        from moss.mini import rotations

        img = Image.new("RGB", (160, 210), "white")
        boxes = [(0, 60, 40, 80), (40, 60, 80, 80), (80, 60, 120, 80)]
        seen = []

        def choose(png, prev):
            seen.append(prev)
            return [3, 4, 8], ["C"]

        result = rotations(img, boxes, boxes[0], choose, True)
        self.assertEqual(seen, ["A", "C", "B"])
        self.assertEqual(
            [v["aligned"] for v in result], [[3, 4, 8], [8, 3, 4], [4, 8, 3]]
        )
