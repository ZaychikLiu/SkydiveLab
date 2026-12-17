"""Capture and replay a synthetic offline UI. The decoder receives PNGs only."""

import argparse
import asyncio
import json
from pathlib import Path
from playwright.async_api import async_playwright

HTML = """<style>
body{background:#edf1f6;color:#132842;font-family:Arial;margin:48px}
header{font-size:18px} h1{font-size:64px;margin:50px 0}
button{font:bold 32px Arial;width:116px;height:72px;margin-right:14px;
background:#183858;color:white;border:0;border-radius:10px}
</style><header>Local workspace</header><h1></h1><main></main>
<script>for (let label of 'ABCD') {
 let b=document.createElement('button'); b.textContent=label;
 b.onclick=()=>document.title+=label;
 document.querySelector('main').append(b)
}</script>"""


async def run(root, result, mode):
    root.mkdir(exist_ok=True, parents=True)
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="chrome", headless=True)
        page = await browser.new_page(
            viewport=dict(width=640, height=384), offline=True
        )

        async def show(name):
            await page.set_content(HTML)
            await page.locator("h1").evaluate("(el,x)=>el.textContent='Click '+x", name)
            await page.mouse.move(1, 1)
            return await page.screenshot()

        if result is None:
            for label in "ABCD":
                (root / (label + ".png")).write_bytes(await show(label))
        else:
            import hashlib
            from score import action, score

            data_set = json.loads(result.read_text())
            score(data_set)
            for row in data_set["trials"]:
                data = await show(row["second"])
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError("capture differs from model input")
                choice = action(row, mode)
                if choice in list("ABCD"):
                    await page.mouse.click(106 + 130 * "ABCD".index(choice), 260)
                clicked = await page.title()
                print(
                    json.dumps(
                        dict(
                            first=row["first"],
                            second=row["second"],
                            clicked=clicked,
                            correct=clicked == row["second"],
                        )
                    )
                )
        await browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--result", type=Path)
    p.add_argument("--mode", choices=["greedy", "response"], default="greedy")
    args = p.parse_args()
    asyncio.run(run(args.root, args.result, args.mode))
