"""Local visual command runner. Input is scoped to an offline browser context."""

import argparse
import asyncio
import json
from pathlib import Path
import re
import shlex

from runtime import Worker, clock, isolated

DEMO = """
<style>
body {background:#10233a;color:#edf6ff;font:18px Arial;margin:32px}
h1 {font:32px Georgia}
button,input {background:#254563;color:white;font:22px Arial;border:0;
border-radius:8px;padding:14px 20px;margin:6px}
input {width:310px;background:#fff;color:#1d3652}
button:hover {background:#235a70}
#notice {color:#83d7c1;font:18px monospace}
</style>
<div>FIELD NOTES &nbsp; / &nbsp; LOCAL WORKSPACE</div>
<h1>Project folders</h1>
<div id="folders"></div>
<p><input placeholder="Search"><button onclick="report()">Find</button></p>
<div id="notice">Ready</div>
<script>
var area = document.querySelector('#folders'), note=document.querySelector('#notice');
for (let label of ['Drafts','Inbox','Archive','Notes']) {
 const b=document.createElement('button'); b.textContent=label;
 b.onclick=()=>{note.textContent='Opened '+label;area.prepend(b)};
 area.append(b)
}
function report(){note.textContent='Query '+document.querySelector('input').value}
</script>
"""


def transcribe(path):
    from faster_whisper import WhisperModel

    model = WhisperModel(
        "base.en",
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        local_files_only=True,
    )
    segments, _ = model.transcribe(path, language="en", beam_size=1)
    return " ".join(s.text.strip() for s in segments).strip(" .!?")


async def run(page, stream):
    await page.set_content(Path(args.html).read_text() if args.html else DEMO)
    await page.evaluate("""() => {
      addEventListener('keydown',e=>{if(e.key==='Escape')haltAgent()},true);
      addEventListener('wheel',e=>{if(e.isTrusted)haltAgent()},true);
    }""")
    ocr = await Worker().open(args.ocr)
    model = None
    pump = asyncio.create_task(stream.pump(args.fps))
    try:
        if args.model:
            model = await Worker().open(*shlex.split(args.model))
        commands = list(args.command)
        if args.audio:
            commands.insert(0, await asyncio.to_thread(transcribe, args.audio))
        await ocr.ask(await stream.grab())
        for command in commands:
            if stream.stopped.is_set():
                break
            start = clock()
            epoch = stream.epoch
            verb, _, target = command.strip().partition(" ")
            verb = verb.lower()
            if verb == "type":
                if not stream.stopped.is_set():
                    await page.keyboard.insert_text(target)
                continue
            if verb == "scroll" and target in ("up", "down"):
                await page.evaluate(
                    "(y)=>window.scrollBy(0,y)", 270 if target == "down" else -270
                )
                continue
            if verb == "ask" and model:
                from realtime import decide

                result = await decide(stream, ocr, model, target)
                print(json.dumps(result))
                if result["events"][-1] != "sent":
                    raise RuntimeError("No safe visual decision")
                continue
            elif verb != "click":
                raise ValueError("Use click, type, scroll or ask with --model")
            target = re.sub(r"^on\s+", "", target, flags=re.I)
            status = "miss"
            for _ in range(4):
                if stream.stopped.is_set():
                    return
                f = await stream.grab()
                pt = await ocr.locate(f, target)
                if pt:
                    status = await stream.commit(f, pt, epoch)
                    if status == "sent":
                        break
                await asyncio.sleep(0.05)
            print(
                json.dumps(
                    dict(
                        action=verb,
                        status=status,
                        seq=stream.seq,
                        elapsed_ms=round((clock() - start) * 1000),
                    )
                )
            )
            if status != "sent":
                raise RuntimeError("No unique stable target")
        if args.expect:
            hits = await ocr.ask(await stream.grab())
            if not any(h["text"].casefold() == args.expect.casefold() for h in hits):
                raise RuntimeError("Final screen did not match")
            print("Verified final screen via OCR")
        if args.show:
            try:
                await asyncio.wait_for(stream.stopped.wait(), 5)
            except asyncio.TimeoutError:
                pass
    finally:
        stream.stop()
        pump.cancel()
        await asyncio.gather(pump, return_exceptions=True)
        await ocr.close()
        if model:
            await model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="*")
    parser.add_argument("--ocr", default="./vision")
    parser.add_argument("--audio")
    parser.add_argument("--model")
    parser.add_argument("--html", help="Trusted self-contained offline HTML")
    parser.add_argument("--expect")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--fps", type=int, choices=range(1, 61), default=12)
    args = parser.parse_args()
    asyncio.run(isolated(run, args.show))
