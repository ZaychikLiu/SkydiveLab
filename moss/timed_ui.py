"""Browser-side evaluation clock for live_ui. Never pass telemetry to a policy."""

import math


def arm(page, case, delay_ms):
    """Schedule one transition after show(). Times refer to DOM updates, not scanout."""
    if not math.isfinite(delay_ms) or not 0 <= delay_ms <= 2147483647:
        raise ValueError("delay_ms must fit the browser timer range")
    schedule(page, [(case["second"], case["after"], delay_ms)])


def schedule(page, updates):
    page.evaluate(
        """updates => {
            const canvas = document.querySelector("h1 canvas");
            const main = document.querySelector("main");
            const previous = window.liveTrial;
            if (previous) {
                previous.timers.forEach(id => clearTimeout(id));
                previous.listeners.abort();
            }
            const trial = window.liveTrial = {
                canvas, listeners: new AbortController(), events: [],
                changes: [], changed: null, start: performance.now()
            };
            const elapsed = () => performance.now() - trial.start;
            main.addEventListener("click", event => {
                const button = event.target.closest("button");
                if (button) trial.events.push({ms: elapsed(), label: button.textContent});
            }, {capture: true, signal: trial.listeners.signal});
            trial.timers = updates.map(([target, layout, delay]) => setTimeout(() => {
                // set_content may reuse the Window. Never touch replacement nodes.
                if (window.liveTrial !== trial || !canvas.isConnected || !main.isConnected)
                    return;
                const ctx = canvas.getContext("2d", {alpha: false});
                ctx.fillStyle = "#f7f9fc";
                ctx.fillRect(0, 0, 640, 180);
                ctx.fillStyle = "#101827";
                ctx.textAlign = "center";
                ctx.font = "900 84px Arial, sans-serif";
                ctx.fillText(target === "STOP" ? target : "Click " + target, 320, 119);
                main.querySelectorAll("button").forEach((b,i) => b.textContent = layout[i]);
                trial.changed = elapsed(); trial.changes.push(trial.changed);
            }, delay));
        }""",
        updates,
    )


def telemetry(page):
    """Return trial-relative milliseconds. changed_ms stays None until callback."""
    return page.evaluate(
        """() => {
            const trial = window.liveTrial;
            if (!trial || !trial.canvas.isConnected) return null;
            return {changed_ms: trial.changed, elapsed_ms: performance.now() - trial.start,
                    events: trial.events};
        }"""
    )
