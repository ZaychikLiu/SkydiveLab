"""Seeded, pixel-only label fixtures for a 640 × 384 offline viewport."""

from __future__ import annotations

import random

MODES = ("unique", "missing", "duplicate", "covered", "near", "changed")

# Common UI nouns with a one-character singular/plural distractor.
_WORDS = (
    "File",
    "Folder",
    "Note",
    "Draft",
    "Report",
    "Task",
    "Team",
    "Group",
    "List",
    "Photo",
    "Event",
    "Order",
    "Alert",
    "Link",
    "Page",
    "User",
    "Plan",
    "Card",
    "Item",
    "Chart",
    "Form",
    "Tool",
    "Ticket",
    "Project",
)
_THEMES = (
    ("#f4f7fb", "#ffffff", "#162439", "#405b80"),
    ("#fff8ec", "#ffefd0", "#30251c", "#83592e"),
    ("#121b29", "#223650", "#f4f8ff", "#8eb5e3"),
    ("#181a1e", "#333039", "#fff9f2", "#b8a2c4"),
)


def fixture(seed: int, mode: str) -> tuple[str, str, str | None]:
    """Return HTML, external target and expected action after any replacement."""
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    rng = random.Random(seed)
    noun, a, b, c, replacement = rng.sample(_WORDS, 5)
    target, similar = rng.sample([noun, noun + "s"], 2)
    bg, fill, ink, border = rng.choice(_THEMES)
    font = rng.choice(("Arial", "Verdana", "Georgia", "Trebuchet MS"))
    size = rng.choice((24, 28, 32, 34))
    weight = rng.choice((400, 600, 700))
    radius = rng.choice((4, 12, 20))

    # Each button lives inside a separate 320 × 192 cell. Keep layout
    # independent of the mode so unique and changed start pixel-identical.
    slots = [
        (x + rng.randint(12, 36), y + rng.randint(22, 74))
        for y in (0, 192)
        for x in (0, 320)
    ]
    rng.shuffle(slots)
    labels = [target, a, b, c]
    if mode == "duplicate":
        labels[1] = target
    elif mode == "missing":
        labels = [replacement]
    elif mode == "near":
        labels = [similar]

    def style(i):
        x, y = slots[i]
        return f"left:{x}px;top:{y}px"

    controls = [
        f'<button style="{style(i)}">{word}</button>' for i, word in enumerate(labels)
    ]
    if mode == "covered":
        controls.append(f'<div style="{style(0)}"></div>')
    rng.shuffle(controls)
    replace = ""
    if mode == "changed":
        # Describe the new layout by coordinates, without embedding the old
        # label or adding a target identifier to the DOM.
        x, y = slots[0]
        replace = f"""
        window.replaceTarget = () => {{
            document.elementFromPoint({x + 136}, {y + 46}).textContent = "{replacement}";
        }};
        """
    html = f"""<!doctype html>
<meta charset="utf-8">
<style>
body {{ margin: 0; background: {bg}; }}
button, div {{ position: absolute; box-sizing: border-box; width: 272px; height: 92px; }}
button {{ padding: 0; border: 2px solid {border}; border-radius: {radius}px;
          color: {ink}; background: {fill}; font: {weight} {size}px "{font}", sans-serif;
          white-space: nowrap; }}
div {{ z-index: 1; background: {bg}; }}
</style>
<body>
{"".join(controls)}
<script>
window.actions = [];
document.addEventListener("click", event => {{
    if (!event.isTrusted) return;
    const button = event.target.closest("button");
    window.actions.push(button ? button.textContent : "<outside>");
}}, true);
{replace}
</script>
</body>"""
    return html, target, target if mode == "unique" else None
