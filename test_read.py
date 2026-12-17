import unittest
from PIL import Image, ImageDraw

from moss.read import controls, decide, point


class Grounding(unittest.TestCase):
    def test_target_follows_label(self):
        for labels in (["Blueberry", "Archive"], ["Archive", "Blueberry"]):
            self.assertEqual(
                point('Click "Archive".', labels, [None, None], [0, 1], None),
                labels.index("Archive"),
            )

    def test_sequence(self):
        query = "Select MX34O and click Submit."
        labels = ["Submit", "MX340", "QQw"]
        self.assertEqual(point(query, labels, [None] * 3, [0, 1, 2], None), 1)
        self.assertEqual(point(query, labels, [None] * 3, [0, 2], None), 0)

    def test_abstain(self):
        self.assertIsNone(point("", ["Inbox", "Archive"], [None, None], [0, 1], None))

    def test_swatch(self):
        img = Image.new("RGB", (160, 210), "white")
        draw = ImageDraw.Draw(img)
        draw.rectangle((0, 0, 159, 49), fill="yellow")
        draw.rectangle((40, 5, 51, 16), fill="purple", outline="black")
        for x, c in [(10, "red"), (80, "purple")]:
            draw.rectangle((x, 60, x + 51, 111), fill=c, outline="black")
        boxes = controls(img)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(decide(img, boxes, set(), lambda im: "", lambda im: "")[0], 1)


class Visible(unittest.TestCase):
    def test_overlapping_center(self):
        from moss.visible import interior
        from moss.read_score import trace

        boxes = [[5, 55, 45, 95], [15, 63, 55, 103]]
        xy = interior(boxes, 0)
        self.assertTrue(xy[0] < 15 or xy[1] < 63)
        step = dict(sha="0" * 64, boxes=boxes, action=0, xy=xy, ms=10)
        self.assertEqual(trace([step], "ocr", True), [10])
        with self.assertRaisesRegex(ValueError, "ambiguous coordinate"):
            trace([dict(step, xy=[25, 75])], "ocr", True)
        self.assertIsNone(interior(boxes[:1] * 2, 0))

    def test_require_selection(self):
        from moss.visible import adjust

        used = {(10, 60, 23, 73)}
        boxes = [(10, 82, 23, 95), (5, 99, 95, 129)]
        info = dict(query="Select QW and click Submit", words=["ZZ", "Submit"])
        img = Image.new("RGB", (160, 210), "white")
        self.assertIsNone(adjust(img, boxes, set(), 1, info))
        self.assertIsNone(adjust(img, boxes, used, 1, info))
        img.putpixel((16, 66), (0, 122, 245))
        self.assertEqual(adjust(img, boxes, used, 1, info), 1)
