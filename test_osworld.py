import hashlib
import tempfile
from pathlib import Path
import unittest
from benchmarks.osworld_release import verified, check_files


class ReleaseTests(unittest.TestCase):
    def test_digest_before_parsing(self):
        blob = b"{}"
        pin = hashlib.sha256(blob).hexdigest()
        self.assertEqual(verified(blob, pin), {})
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            verified(b"not json", pin)

    def test_inventory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "task_001.py"
            payload = b"raise RuntimeError()"
            files = {
                path.name: dict(
                    size=len(payload), sha256=hashlib.sha256(payload).hexdigest()
                )
            }
            with self.assertRaises(ValueError):
                check_files(root, files)
            path.write_bytes(payload)
            self.assertEqual(check_files(root, files), 1)
            path.write_bytes(b"X" * len(payload))
            with self.assertRaisesRegex(ValueError, "digest"):
                check_files(root, files)
            path.write_bytes(payload)
            extra = root / "task_002.py"
            extra.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "unexpected"):
                check_files(root, files)
            extra.rename(root / "target")
            path.unlink()
            path.symlink_to(root / "target")
            with self.assertRaisesRegex(ValueError, "file type"):
                check_files(root, files)
