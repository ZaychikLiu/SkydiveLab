"""Observe trusted Chrome clicks when a user changes goals during streaming."""

import argparse, asyncio, json, random
from runtime import Worker, isolated, clock
from realtime import CommandInput
from streaming import Streaming
from workflow import run_goal

MENU = {
    "Travel": ["Hotel", "Flights", "Rail"],
    "Music": ["Albums", "Tracks", "Artists"],
    "Books": ["Fiction", "History", "Poetry"],
}
HTML = """<style>body{font:22px Arial;margin:38px;color:white;background:#112741}
button{font:23px Arial;color:white;background:#255279;border:0;padding:15px;margin:8px}
h1{font:30px Arial}</style><h1></h1><section></section><script>
window.actions=[];
function setup(menu){
const title=document.querySelector('h1'), panel=document.querySelector('section');
function draw(folder,item){
title.textContent=item?'Viewing '+item:folder||'Library';
panel.replaceChildren();
const labels=item?['Back']:folder?[...menu[folder],'Back']:Object.keys(menu);
for(const label of labels){
 const b=document.createElement('button'); b.textContent=label;
 b.onclick=()=>label==='Back'?draw():folder?draw(folder,label):draw(label);
 panel.append(b);
}}
draw();
}
document.addEventListener('click',e=>{if(e.isTrusted)actions.push(e.target.tagName==='BUTTON'?e.target.textContent:'MISS')},true)
</script>"""


async def trial(page, stream, backend, seed, mode):
    rng = random.Random(seed)
    a, b = rng.sample(list(MENU), 2)
    x, y = rng.choice(MENU[a]), rng.choice(MENU[b])
    menu = {k: rng.sample(MENU[k], 3) for k in rng.sample(list(MENU), 3)}
    await page.set_content(HTML)
    await page.evaluate("setup", menu)
    commands = CommandInput(stream)

    def request(folder, name):
        return f"Navigate to {name} inside {folder}. If you are in a different folder use Back.\n".encode()

    commands.feed(request(a, x))
    allowed = set(MENU) | {"Back"} | set(sum(MENU.values(), []))
    ocr = await Worker().open(args.ocr)
    pump = asyncio.create_task(stream.pump(15))
    entered = asyncio.Event()
    marker = None
    results = []
    old_epoch = stream.epoch
    backend.trace.clear()
    backend.first.clear()

    class Observer:
        async def ask(self, frame, goal):
            if len(backend.trace) == 1:
                backend.first.clear()
                entered.set()
            return await backend.ask(frame, goal)

    async def update():
        nonlocal marker
        await entered.wait()
        await backend.first.wait()
        marker = dict(
            stream_open=backend.trace[1]["state"] == "pending", seq=stream.seq
        )
        start = clock()
        if mode == "stop":
            commands.feed(b"stop\n")
        elif mode == "replace":
            commands.feed(request(b, y))
        elif mode == "scene":
            await page.evaluate("document.querySelector('button:last-child').click()")
        marker["ms"] = round(1000 * (clock() - start))

    change = asyncio.create_task(update()) if mode != "stable" else None
    try:
        while not commands.queue.empty():
            epoch, goal = commands.queue.get_nowait()
            commands.interrupt.clear()
            target = x if epoch == old_epoch else y
            job = asyncio.create_task(
                run_goal(
                    stream,
                    ocr,
                    Observer(),
                    goal,
                    "Viewing " + target,
                    allowed,
                    epoch,
                    repeatable=MENU,
                )
            )
            signal = asyncio.create_task(commands.interrupt.wait())
            try:
                ready, _ = await asyncio.wait(
                    [job, signal], return_when=asyncio.FIRST_COMPLETED
                )
                if job in ready:
                    results.append(job.result())
                else:
                    results.append(dict(events=["interrupted"]))
            finally:
                job.cancel()
                signal.cancel()
                await asyncio.gather(job, signal, return_exceptions=True)
            if epoch != stream.epoch and not commands.queue.empty():
                # Cancellation may leave a partial OCR line in a subprocess pipe.
                await ocr.close()
                ocr = await Worker().open(args.ocr)
        if change and change.done():
            change.result()
        actions = await page.evaluate("actions")
        final = await page.locator("h1").inner_text()
        expected = {
            "stable": [a, x],
            "stop": [a],
            "replace": [a, "Back", b, y],
            "scene": [a, a, x],
        }[mode]
        title = {"stop": a, "replace": "Viewing " + y}.get(mode, "Viewing " + x)
        correct = (
            actions == expected
            and final == title
            and (mode == "stable" or marker is not None)
            and (mode == "stop" or results[-1]["events"][-1] == "verified")
        )
        print(
            json.dumps(
                dict(
                    model=backend.model,
                    seed=seed,
                    mode=mode,
                    expected=expected,
                    actions=actions,
                    final=final,
                    marker=marker,
                    results=results,
                    requests=backend.trace,
                    correct=correct,
                )
            ),
            flush=True,
        )
    finally:
        tasks = [pump] + ([change] if change else [])
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await ocr.close()


async def main(page, stream):
    async with Streaming(args.model) as backend:
        for seed in range(args.seed, args.seed + args.count):
            for mode in ("stable", "stop", "replace", "scene"):
                await trial(page, stream, backend, seed, mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="deepseek-v4.1-flash")
    p.add_argument("--ocr", default="./vision")
    p.add_argument("--seed", type=int, default=511)
    p.add_argument("--count", type=int, default=1)
    args = p.parse_args()
    asyncio.run(isolated(main))
