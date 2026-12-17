"""Black-box browser trials. Only the fixture and scorer access the DOM."""

import argparse
import asyncio
import json
import random
from pathlib import Path

from runtime import Worker, beacon, isolated

HTML = """
<style>
body {background:#112235;color:white;font:22px system-ui}
button {position:absolute;width:170px;height:64px;border:0;border-radius:9px;
background:#394967;color:white;font:24px Arial}
</style><p>Workspace / Choose a folder</p>
<script>
let buttons = [], result, desired, begin, flipped, timer;
for(let i=0;i<6;i++){
 let b=document.createElement('button');
 b.style.left=(28+(i%3)*205)+'px'; b.style.top=(94+Math.floor(i/3)*140)+'px';
 b.onclick=()=>{if(!result)result={ok:i===desired,ms:performance.now()-begin,flipped}};
 buttons.push(b);document.body.append(b)
}
function show(i,ocr){
 desired=i;begin=performance.now();
 buttons.forEach((b,k)=>{
   b.textContent=k===i && ocr?'Archive':['Drafts','Inbox','Gallery','News','Local','Notes'][k];
   b.style.background=k===i && !ocr?'#12cf82':'#394967'
 })
}
function reset([i,ocr]){
 clearTimeout(timer); result=null;flipped=false;show(i,ocr)
}
function perturb([i,ocr,delay]){
 timer=setTimeout(()=>{flipped=true;show(i,ocr)},delay)
}
document.onkeydown=e=>{if(e.key==='Escape')haltAgent()}
</script>"""


async def run(page, stream):
    await page.set_content(HTML)
    worker = await Worker().open(args.ocr) if args.ocr else None
    rng = random.Random(args.seed)
    pairs = [rng.sample(range(6), 2) for _ in range(args.n)]
    rows = []
    try:
        if worker:
            await worker.ask(await stream.grab())
        for trial, (i, j) in enumerate(pairs):
            modes = ["serial", "live", "guard", "recheck"]
            rng.shuffle(modes)
            for mode in modes:
                if stream.stopped.is_set():
                    return
                await page.evaluate("reset", [i, bool(worker)])
                f = await stream.grab()
                moving = trial % 2 == 0
                if moving:
                    await page.evaluate("perturb", [j, bool(worker), 24 + trial % 36])
                task = asyncio.create_task(stream.pump()) if mode != "serial" else None
                events = []
                try:
                    for attempt in range(3):
                        epoch = stream.epoch
                        pt = await worker.locate(f, "Archive") if worker else beacon(f)
                        if not attempt or mode != "recheck":
                            await asyncio.sleep(args.delay / 1000)
                        status = (
                            await stream.commit(
                                f, pt, epoch, mode in ("guard", "recheck")
                            )
                            if pt
                            else "miss"
                        )
                        events.append(status)
                        if status in ("sent", "stopped"):
                            break
                        f = await stream.grab()
                finally:
                    if task:
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                result = await page.evaluate("result")
                rows.append(
                    dict(
                        trial=trial,
                        mode=mode,
                        moving=moving,
                        events=events,
                        result=result,
                    )
                )
        Path(args.output).write_text(
            json.dumps(
                dict(
                    config=dict(
                        n=args.n, seed=args.seed, delay=args.delay, ocr=bool(worker)
                    ),
                    rows=rows,
                ),
                indent=1,
            )
        )
        for m in modes:
            for moving in (False, True):
                group = [r for r in rows if r["mode"] == m and r["moving"] == moving]
                times = sorted(
                    r["result"]["ms"]
                    for r in group
                    if r["result"] and r["result"]["ok"]
                )
                print(
                    m,
                    moving,
                    len(times),
                    len(group),
                    "miss",
                    sum(not r["result"] for r in group),
                    "p50/p95",
                    [round(times[int((len(times) - 1) * q)]) for q in (0.5, 0.95)]
                    if times
                    else "-",
                )
    finally:
        if worker:
            await worker.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ocr")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--delay", type=int, default=105)
    parser.add_argument("--seed", type=int, default=1218)
    parser.add_argument("--output", default="trials.json")
    args = parser.parse_args()
    asyncio.run(isolated(run))
