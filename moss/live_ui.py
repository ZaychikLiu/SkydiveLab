"""Offline synchronous Playwright fixture for mid-decode command changes."""

import random

LABELS = "EFGH"


def cases(seed=1218):
    rng = random.Random(seed)
    order = rng.sample(LABELS, 4)
    result = []
    for i, first in enumerate(order):
        for offset in (0, 1, 2, None):
            kind = "stop" if offset is None else ("switch" if offset else "stable")
            second = "STOP" if offset is None else order[(i + offset) % 4]
            before = "".join(rng.sample(LABELS, 4))
            after = before
            if kind != "stable":
                while any(a == b for a, b in zip(before, after)):
                    after = "".join(rng.sample(LABELS, 4))
            result.append(
                dict(first=first, second=second, kind=kind, before=before, after=after)
            )
    rng.shuffle(result)
    return result


_HTML = """<!doctype html><meta charset="utf-8">
<style>
* { box-sizing: border-box }
body { margin: 0; width: 640px; height: 384px; background: #f7f9fc }
h1, button { color: #101827; font: 900 84px/1 Arial, sans-serif }
h1 { margin: 0; height: 180px; display: grid; place-items: center }
main { display: flex; gap: 16px; margin: 30px 40px 0 }
button { display: grid; place-items: center; width: 128px; height: 120px;
         background: white; border: 4px solid #101827; border-radius: 10px;
         padding: 0; font-size: 76px }
</style>
<h1><canvas width="640" height="180"></canvas></h1><main></main>
<script>
window.clickLog = [];
for(let i=0; i<4; i++){
  const button = document.createElement("button");
  button.onclick = () => window.clickLog.push(button.textContent);
  document.querySelector("main").append(button);
}
</script>"""


def show(page, case, changed=False):
    """Start a trial, or atomically change its prompt and labels in place."""
    if not changed:
        page.set_viewport_size({"width": 640, "height": 384})
        page.set_content(_HTML)
    target = case["second" if changed else "first"]
    layout = case["after" if changed else "before"]
    page.evaluate(
        """([target, layout]) => {
        const ctx=document.querySelector("canvas").getContext("2d",{alpha:false});
        ctx.fillStyle="#f7f9fc";
        ctx.fillRect(0,0,640,180);
        ctx.fillStyle="#101827";
        ctx.textAlign="center";
        ctx.font="900 84px Arial, sans-serif";
        ctx.fillText(target === "STOP" ? target : "Click " + target,320,119);
        document.querySelectorAll("button").forEach((b,i) => b.textContent = layout[i]);
    }""",
        [target, layout],
    )


def history(page):
    return page.evaluate("() => window.clickLog.slice()")


def score(page, case):
    """Exactly one final-target click, or an empty log for STOP."""
    return history(page) == ([] if case["kind"] == "stop" else [case["second"]])
