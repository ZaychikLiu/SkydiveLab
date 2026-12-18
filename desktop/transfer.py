"""Pair an unmodified xterm with IDLE on an isolated Linux display."""

import argparse, hashlib, json
from edit import Refused
from transfer_plan import fixture, MODES, transfer, parse_packet, full_fixture


import os, sys, subprocess, time
from idle_demo import server, Desktop, Image, X, PSM, PyTessBaseAPI


def start(home, env):
    return subprocess.Popen(
        [
            "xterm",
            "-geometry",
            "34x11+1120+0",
            "-fa",
            "Liberation Mono",
            "-fs",
            "18",
            "-fg",
            "black",
            "-bg",
            "white",
            "-b",
            "12",
            "-e",
            sys.executable,
            "-u",
            "-c",
            DISPLAY,
        ],
        cwd=home,
        env=env,
    )


DISPLAY = """from pathlib import Path
import time
last=None
while True:
 data=Path("feed.txt").read_text()
 if last!=data:
  print("\\033[?25l\\033[2J\\033[H"+data,flush=True)
  last=data
 time.sleep(0.025)
"""


def source_image(root):
    pix = root.get_image(1120, 0, 640, 400, X.ZPixmap, 0xFFFFFFFF)
    return Image.frombytes("RGB", (640, 400), pix.data, "raw", "BGRX")


class Editor(Desktop):
    def read(self):
        rows = super().read()
        self.bottom = max((r.y for r in rows), default=800)
        return rows

    def unchanged(self):
        from PIL import ImageChops

        change = ImageChops.difference(self.last, self.snap())
        box = change.getbbox()
        if box is None:
            return True
        self.deltas.append(list(box))
        x, y, right, bottom = box
        return (
            x == 6
            and right - x == 1
            and self.bottom + 10 < y
            and bottom - y == 29
            and change.crop(box).convert("L").getextrema()[0] > 0
        )

    def focused(self):
        return (
            self.app.poll() is None
            and self.term.poll() is None
            and sorted(w.id for w in self.windows())
            == sorted([self.win.id, self.viewer.id])
            and self.d.get_input_focus().focus == self.win
        )


class Source:
    def __init__(self, ui):
        self.ui = ui
        self.packets = []
        self.checks = []

    def snap(self):
        return source_image(self.ui.root).crop((6, 6, 452, 295))

    def same(self):
        same = self.snap().tobytes() == self.saved
        self.checks.append([len(self.ui.actions), same])
        return same

    def read_packet(self):
        image = self.snap()
        self.saved = image.tobytes()
        self.ui.ocr.SetImage(image)
        packet = [
            s.strip() for s in self.ui.ocr.GetUTF8Text().splitlines() if s.strip()
        ]
        self.packets.append(packet)
        if not self.same():
            raise Refused("source moved during recognition")
        return parse_packet(packet)


def write(home, packet):
    temp = home / "new.txt"
    temp.write_text("\n".join(packet))
    temp.replace(home / "feed.txt")


def version(file):
    stat = file.stat()
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_mtime_ns,
        hashlib.sha256(file.read_bytes()).digest(),
    )


def trial(d, env, home, ocr, seed, mode, scopes=None):
    rows, orders = fixture(seed)
    if scopes is not None:
        rows, packet = full_fixture(seed)
        orders = [packet]
        if mode == "instruction":
            orders[0][-2] = "Save All"
        if mode == "repeated":
            orders[0][-2] = orders[0][1]
    if mode == "duplicate":
        orders[0][1] = orders[0][2]
    if mode == "unknown":
        orders[0][1] = "Action Execute"
    write(home, orders[0])
    file = home / "notes.txt"
    file.write_text("\n".join(rows) + "\n")
    ident = version(file)
    app = subprocess.Popen(
        [sys.executable, "-m", "idlelib", "-e", str(file)], cwd=home, env=env
    )
    term = None
    try:
        ui = Editor(d, ocr, app)
        ui.deltas = []
        term = ui.term = start(home, env)
        for _ in range(140):
            others = [w for w in ui.windows() if w != ui.win]
            if len(others) == 1 and others[0].get_wm_class() == ("xterm", "XTerm"):
                ui.viewer = others[0]
                break
            if term.poll() is not None:
                break
            time.sleep(0.02)
        else:
            raise RuntimeError("no terminal")
        if not hasattr(ui, "viewer"):
            raise RuntimeError("terminal exited")
        ui.win.set_input_focus(X.RevertToParent, X.CurrentTime)
        d.sync()
        time.sleep(0.24)
        ui.key("End", "Control_L")
        ui.actions.clear()
        src = Source(ui)
        if mode == "cached":
            # Deliberate negative control. Log a changed source but ignore it.
            compare = src.same

            def cached():
                compare()
                return True

            src.same = cached
        injections = []
        old = ui.key
        staged = 0

        def key(k, mod=None):
            nonlocal staged
            old(k, mod)
            if (k, mod) != ("End", "Control_L"):
                return
            staged += 1
            if scopes is not None:
                if staged == 1 and mode in ("correct", "withdraw", "outside", "lost"):
                    injections.append(len(ui.actions))
                    if mode == "outside":
                        file.write_text("External Update\n")
                    if mode == "lost":
                        ui.viewer.set_input_focus(X.RevertToParent, X.CurrentTime)
                        d.sync()
                return
            if (
                (mode in ("revise", "churn") and staged == 1)
                or (mode == "churn" and staged == 2)
                or (
                    mode in ("late", "external", "focus", "cancel", "cached")
                    and staged == 3
                )
            ):
                injections.append(len(ui.actions))
                if mode == "external":
                    file.write_text("External Update\n")
                elif mode == "focus":
                    ui.viewer.set_input_focus(X.RevertToParent, X.CurrentTime)
                    d.sync()
                elif mode == "cancel":
                    ui.epoch += 1
                else:
                    write(home, orders[len(injections)])
                    time.sleep(0.12)

        ui.key = key
        start_t = time.monotonic()
        try:

            def authorize():
                index = int(bool(injections) and mode in ("correct", "withdraw"))
                return scopes[index]

            transfer(
                ui,
                src,
                lambda: version(file) == ident,
                authorize=authorize if scopes is not None else None,
            )
            status = "save"
        except Refused as error:
            status = str(error)
        duration = round((time.monotonic() - start_t) * 1000, 2)
        time.sleep(0.16)
        return dict(
            seed=seed,
            mode=mode,
            status=status,
            packets=src.packets,
            checks=src.checks,
            deltas=ui.deltas,
            actions=ui.actions,
            reads=ui.reads,
            injections=injections,
            after=file.read_text(),
            ms=duration,
        )
    finally:
        for p in (term, app):
            if p:
                p.terminate()
                p.wait()
        d.sync()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=701)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--goals", help="JSONL response pairs, or - for standard input")
    p.add_argument(
        "--stress",
        action="store_true",
        help="Include nine interventions on a 32-request development replay",
    )
    args = p.parse_args()
    if args.stress and not args.goals:
        p.error("--stress requires --goals")
    if args.goals:
        from scope import authorized
        from pathlib import Path

        lines = (
            sys.stdin
            if args.goals == "-"
            else Path(args.goals).read_text().splitlines()
        )
        pairs = [json.loads(line) for line in lines]
        if args.stress and len(pairs) != 32:
            p.error("expected 32 response pairs")
        selected = [authorized(pair) for pair in pairs]
    with (
        server(1840) as (d, env, home),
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
        if args.goals:
            from scope_cases import scenarios

            for seed, mode, indices in scenarios(args.seed, len(pairs)):
                if mode != "single" and not args.stress:
                    continue
                result = trial(
                    d, env, home, ocr, seed, mode, [selected[i] for i in indices]
                )
                print(json.dumps(dict(result, indices=indices)), flush=True)
            return
        for seed in range(args.seed, args.seed + args.count):
            for mode in MODES:
                print(json.dumps(trial(d, env, home, ocr, seed, mode)), flush=True)


if __name__ == "__main__":
    main()
