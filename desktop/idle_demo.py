"""Edit synthetic notes on a private X server with unmodified Python IDLE."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import secrets
import signal
import subprocess
import sys
import tempfile
import time

from PIL import Image, ImageOps
from Xlib import display, X, XK
from Xlib.ext import xtest
from tesserocr import PSM, RIL, PyTessBaseAPI, iterate_level
from cases import cases
from edit import Line, Refused, edit, capitals, request


@contextmanager
def server(width=1120):
    with tempfile.TemporaryDirectory() as folder:
        home = Path(folder)
        display_name = f":{5000 + secrets.randbelow(20000)}"
        auth = home / "auth"
        auth.touch(mode=0o600)
        env = dict(os.environ, DISPLAY=display_name, XAUTHORITY=str(auth), HOME=folder)
        subprocess.run(
            ["xauth", "-q"],
            input=f"add {display_name} . {secrets.token_hex(16)}\n",
            text=True,
            check=True,
            env=env,
        )
        proc = subprocess.Popen(
            [
                "Xvfb",
                display_name,
                "-auth",
                str(auth),
                "-screen",
                "0",
                f"{width}x800x24",
                "-nolisten",
                "tcp",
            ],
            env=env,
            start_new_session=True,
        )
        try:
            time.sleep(0.6)
            if proc.poll() is not None:
                raise RuntimeError("private display unavailable")
            previous = os.environ.get("XAUTHORITY")
            os.environ["XAUTHORITY"] = str(auth)
            try:
                d = display.Display(display_name)
            finally:
                if previous is None:
                    del os.environ["XAUTHORITY"]
                else:
                    os.environ["XAUTHORITY"] = previous
            try:
                yield d, env, home
            finally:
                d.close()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(2)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


class Desktop:
    def __init__(self, d, ocr, app):
        self.d, self.ocr, self.app = d, ocr, app
        self.root = d.screen().root
        self.epoch = 0
        self.actions = []
        self.reads = []
        for _ in range(150):
            visible = self.windows()
            if len(visible) == 1 and visible[0].get_wm_class() == (
                "!listedtoplevel",
                "Toplevel",
            ):
                self.win = visible[0]
                self.win.set_input_focus(X.RevertToParent, X.CurrentTime)
                d.sync()
                time.sleep(0.12)
                return
            time.sleep(0.02)
        raise RuntimeError("expected one IDLE editor")

    def windows(self):
        return [
            w
            for w in self.root.query_tree().children
            if w.get_attributes().map_state == X.IsViewable
        ]

    def focused(self):
        return (
            self.app.poll() is None
            and self.windows() == [self.win]
            and self.d.get_input_focus().focus == self.win
        )

    def snap(self):
        pixels = self.root.get_image(0, 0, 1120, 800, X.ZPixmap, 0xFFFFFFFF)
        return Image.frombytes("RGB", (1120, 800), pixels.data, "raw", "BGRX")

    def read(self):
        time.sleep(0.08)
        self.last = self.snap()
        self.ocr.SetImage(self.last)
        self.ocr.Recognize()
        lines = []
        boxes = []
        for row in iterate_level(self.ocr.GetIterator(), RIL.TEXTLINE):
            if row.Empty(RIL.TEXTLINE):
                continue
            text = row.GetUTF8Text(RIL.TEXTLINE).strip()
            if text.startswith(("Ln:", "File Edit ")):
                continue
            x, y, r, b = row.BoundingBox(RIL.TEXTLINE)
            if text == "|" and r - x <= 4:
                continue
            boxes.append((x, y, r, b, text))
        for x, y, r, b, text in boxes:
            if any(word[0].islower() for word in text.split()):
                strip = self.last.crop((x, y, r, b)).convert("L")
                text = capitals(strip, text)
                strip = ImageOps.expand(strip, 10, fill=255)
                self.ocr.SetPageSegMode(PSM.SINGLE_LINE)
                try:
                    for scale in (2, 3):
                        self.ocr.SetImage(
                            strip.resize(
                                (strip.width * scale, strip.height * scale),
                                Image.Resampling.LANCZOS,
                            )
                        )
                        alt = self.ocr.GetUTF8Text().strip()
                        if alt.casefold() == text.casefold() and alt.istitle():
                            text = alt
                            break
                finally:
                    self.ocr.SetPageSegMode(PSM.SPARSE_TEXT)
            lines.append(Line(text, (x + r) // 2, (y + b) // 2))
        lines.sort(key=lambda r: r.y)
        self.reads.append([r.text for r in lines])
        return lines

    def unchanged(self):
        return self.last.tobytes() == self.snap().tobytes()

    def click(self, x, y):
        self.actions.append(["click", x, y])
        xtest.fake_input(self.d, X.MotionNotify, x=x, y=y)
        xtest.fake_input(self.d, X.ButtonPress, 1)
        xtest.fake_input(self.d, X.ButtonRelease, 1)
        self.d.sync()

    def key(self, key, mod=None):
        code = self.d.keysym_to_keycode(XK.string_to_keysym(key))
        modifier = self.d.keysym_to_keycode(XK.string_to_keysym(mod)) if mod else None
        if not code or mod and not modifier:
            raise Refused("unknown key")
        self.actions.append([key, mod])
        if modifier:
            xtest.fake_input(self.d, X.KeyPress, modifier)
        try:
            xtest.fake_input(self.d, X.KeyPress, code)
            xtest.fake_input(self.d, X.KeyRelease, code)
        finally:
            if modifier:
                xtest.fake_input(self.d, X.KeyRelease, modifier)
            self.d.sync()


def trial(d, env, home, ocr, rows, plan, fault):
    file = home / "notes.txt"
    before = "\n".join(rows) + "\n"
    file.write_text(before)
    app = subprocess.Popen(
        [sys.executable, "-m", "idlelib", "-e", str(file)], cwd=home, env=env
    )
    try:
        ui = Desktop(d, ocr, app)
        if not ui.focused():
            raise RuntimeError("editor focus unavailable")
        ui.key("End", "Control_L")
        ui.actions.clear()
        original = ui.key
        original_check = ui.unchanged
        injected = []

        def changed():
            if fault == "replace" and not injected:
                injected.append(len(ui.actions))
                original("z")
                time.sleep(0.08)
            return original_check()

        ui.unchanged = changed

        def inject(key, mod=None):
            if fault == "corrupt" and len(ui.actions) == 4:
                injected.append(len(ui.actions))
                key = "z"
            original(key, mod)
            if fault == "late" and mod == "Control_L" and key == "End":
                injected.append(len(ui.actions))
                ui.epoch += 1
            if len(ui.actions) == 7 and fault in ("cancel", "focus"):
                injected.append(len(ui.actions))
                if fault == "cancel":
                    ui.epoch += 1
                if fault == "focus":
                    ui.root.set_input_focus(X.RevertToParent, X.CurrentTime)
                    d.sync()

        ui.key = inject
        start = time.monotonic()
        try:
            edit(ui, plan)
            status = "save"
        except Refused as err:
            status = str(err)
        elapsed = round(1000 * (time.monotonic() - start), 2)
        time.sleep(0.16)
        after = file.read_text()
        expected = before
        if not fault:
            for old, new in plan:
                expected = expected.replace(old + "\n", new + "\n")
        return dict(
            before=before,
            plan=plan,
            fault=fault,
            status=status,
            actions=ui.actions,
            reads=ui.reads,
            injected=injected,
            after=after,
            ms=elapsed,
            ok=after == expected and (status == "save") == (not fault),
        )
    finally:
        app.terminate()
        app.wait()
        d.sync()


def main(args):
    if args.request:
        lines, plan = request(json.load(sys.stdin))
    with (
        server() as (d, env, home),
        PyTessBaseAPI(
            path=os.environ["TESSDATA_PREFIX"], lang="eng", psm=PSM.SPARSE_TEXT
        ) as ocr,
    ):
        ocr.SetVariable("classify_enable_learning", "0")
        cfg = home / ".idlerc"
        cfg.mkdir()
        (cfg / "config-main.cfg").write_text(
            "[EditorWindow]\nwidth=54\nheight=18\nfont=liberation mono\nfont-size=18\nfont-bold=0\n"
        )
        if args.request:
            result = trial(d, env, home, ocr, lines, plan, "")
            print(json.dumps(result), flush=True)
            if not result["ok"]:
                raise SystemExit(1)
            return
        if args.lower:
            for n in range(args.count):
                rows = ["Team Maple", "Region west", "Venue London", "City Berlin"]
                rows = rows[n % 4 :] + rows[: n % 4]
                print(
                    json.dumps(
                        trial(
                            d,
                            env,
                            home,
                            ocr,
                            rows,
                            [("Region West", "Region East")],
                            "missing",
                        )
                    ),
                    flush=True,
                )
            return
        if args.varied:
            for rows, plan, fault in cases(args.seed, args.count):
                print(
                    json.dumps(trial(d, env, home, ocr, rows, plan, fault)), flush=True
                )
            return
        rng = random.Random(args.seed)
        for i in range(args.count):
            rows = [
                "Project Iris",
                "Venue London",
                "Owner Alex",
                "Status Pending",
                "Room Green",
            ]
            rng.shuffle(rows)
            fault = ("", "", "cancel", "focus", "missing", "duplicate")[i % 6]
            if fault == "duplicate":
                rows.append("Venue London")
            if fault == "missing":
                rows.remove("Venue London")
            plan = [("Venue London", "Venue Paris"), ("Status Pending", "Status Ready")]
            print(json.dumps(trial(d, env, home, ocr, rows, plan, fault)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--request", action="store_true")
    p.add_argument("--lower", action="store_true")
    p.add_argument("--varied", action="store_true")
    p.add_argument("--seed", type=int, default=511)
    p.add_argument("--count", type=int, default=12)
    main(p.parse_args())
