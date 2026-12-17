"""Custom layout interventions on offline MiniWoB pages. No DOM access in policy."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
from time import monotonic

from PIL import Image
from playwright.sync_api import sync_playwright

from read import controls, decide, recognizer

# The evaluator translates existing controls. Listeners and task rewards stay intact.
ARM = """({selector,move,delay})=>{
 const items=Array.from(document.querySelectorAll(selector));
 if(items.length<2) throw new Error("missing alternatives");
 const pos=items.map(e=>e.getBoundingClientRect());
 const start=performance.now();
 window.audit={events:[],update:null};
 document.addEventListener("click",e=>{
   if(e.isTrusted) audit.events.push([performance.now()-start,e.clientX,e.clientY]);
 },true);
 setTimeout(()=>{
   if(move) items.forEach((e,i)=>{
      const a=pos[i],b=pos[(i+1)%pos.length];
      e.style.transform="translate("+(b.x-a.x)+"px,"+(b.y-a.y)+"px)";
   });
   audit.update=performance.now()-start;
 },delay);
}"""
TARGETS = {
    "click-test-2": "#area button",
    "click-button-sequence": "#area button",
    "click-color": "#area .color",
}


def snap(page):
    return Image.open(
        io.BytesIO(page.screenshot(clip=dict(x=0, y=0, width=160, height=210)))
    ).convert("RGB")


def digest(img):
    return hashlib.sha256(img.tobytes()).hexdigest()


def plan(img, used, ocr):
    boxes = controls(img)
    index, detail = decide(img, boxes, used, ocr, ocr)
    return boxes[index] if index is not None else None, detail.get("query", "")


def episode(page, root, task, seed, move, guard, pool, ocr):
    page.mouse.move(300, 250)
    page.goto((root / (task + ".html")).resolve().as_uri())
    page.evaluate(
        "s=>{Math.seedrandom(s);core.setDataMode('test');core.startEpisodeReal()}", seed
    )
    page.wait_for_function("WOB_TASK_READY", timeout=4000)
    used = set()
    trace = []
    start = monotonic()
    for step in range(3):
        if page.evaluate("WOB_DONE_GLOBAL"):
            break
        frame = snap(page)
        if step == 0:
            page.evaluate(ARM, dict(selector=TARGETS[task], move=move, delay=12))
        for attempt in range(3):
            decision = pool.submit(plan, frame, used, ocr)
            current = snap(page)
            box, query = decision.result()
            final = snap(page)
            stale = digest(frame) != digest(current) or digest(frame) != digest(final)
            row = dict(
                before=digest(frame),
                during=digest(current),
                after=digest(final),
                query=query,
                box=box,
                step=step,
                clicked=False,
            )
            trace.append(row)
            if guard and stale:
                frame = final
                continue
            if box is None or page.evaluate("WOB_DONE_GLOBAL"):
                break
            l, t, r, b = box
            page.mouse.click((l + r) // 2, (t + b) // 2)
            row["clicked"] = True
            used.add(box)
            break
        if not trace[-1]["clicked"]:
            break
    done, raw, audit = page.evaluate("[WOB_DONE_GLOBAL,WOB_RAW_REWARD_GLOBAL,audit]")
    events = audit["events"]
    if len(events) != sum(row["clicked"] for row in trace):
        raise ValueError("browser events do not match dispatches")
    ordered = audit["update"] is not None and all(
        e[0] >= audit["update"] for e in events
    )
    return dict(
        task=task,
        seed=seed,
        move=move,
        guard=guard,
        trace=trace,
        audit=audit,
        done=done,
        raw=raw if done else None,
        ordered=ordered,
        success=bool(done and raw == 1 and ordered and events),
        ms=round((monotonic() - start) * 1000),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("tessdata", type=Path)
    p.add_argument("--channel")
    p.add_argument("--start", type=int, default=300)
    p.add_argument("--count", type=int, default=10)
    args = p.parse_args()
    with sync_playwright() as pw, ThreadPoolExecutor(1) as pool:
        ocr = pool.submit(recognizer, args.tessdata).result()
        b = pw.chromium.launch(
            channel=args.channel, args=["--disable-lcd-text", "--disable-gpu"]
        )
        page = b.new_page(
            offline=True, service_workers="block", viewport=dict(width=500, height=320)
        )
        for task in TARGETS:
            for seed in range(args.start, args.start + args.count):
                for move in [False, True]:
                    for guard in [True, False] if seed % 2 else [False, True]:
                        result = episode(
                            page, args.root, task, seed, move, guard, pool, ocr
                        )
                        print(json.dumps(dict(result, browser=b.version)), flush=True)
        b.close()


if __name__ == "__main__":
    main()
