"""Plan labels only. Re-read the expected heading and control for every dispatch."""

import asyncio
from runtime import clock


def parse_path(text, allowed, maximum):
    if not isinstance(text, str) or not text.isprintable():
        return ()
    parts = tuple(part.strip() for part in text.split(">"))
    if not 1 <= len(parts) <= maximum or any(not p or p not in allowed for p in parts):
        return ()
    return parts


def heading(hits):
    top = [h["text"] for h in hits if h["y"] + h["h"] / 2 < 0.24]
    return top[0] if len(top) == 1 else None


def target(frame, hits, label):
    matches = [h for h in hits if h["text"] == label]
    if len(matches) != 1 or matches[0]["y"] < 0.24:
        return None
    h = matches[0]
    w, height = frame.image.size
    return int(w * (h["x"] + h["w"] / 2)), int(height * (h["y"] + h["h"] / 2))


async def observe(model, stream, frame, goal, instruction):
    ask = asyncio.create_task(model.ask(frame, goal, instruction=instruction))
    changed = asyncio.create_task(stream.changed_since(frame))
    try:
        done, _ = await asyncio.wait(
            [ask, changed], return_when=asyncio.FIRST_COMPLETED
        )
        if changed in done:
            return {"invalidated": True}
        return ask.result()
    finally:
        ask.cancel()
        changed.cancel()
        await asyncio.gather(ask, changed, return_exceptions=True)


async def navigate(
    stream,
    ocr,
    model,
    goal,
    folders,
    items,
    epoch,
    *,
    plan=True,
    checker=None,
    settle=0.0,
):
    """Specific contract for the reversible Library demo. No ground truth target input."""
    if epoch != stream.epoch or stream.stopped.is_set():
        return ["withdrawn"]
    review = None
    if checker is not None and getattr(checker, "parallel", False):
        review = asyncio.create_task(asyncio.to_thread(checker.inspect, goal))
    try:
        return await _navigate(
            stream,
            ocr,
            model,
            goal,
            folders,
            items,
            epoch,
            plan,
            checker,
            review,
            settle,
        )
    finally:
        if review is not None:
            review.cancel()
            await asyncio.gather(review, return_exceptions=True)


async def _navigate(
    stream, ocr, model, goal, folders, items, epoch, plan, checker, review, settle
):
    folders, items = set(folders), set(items)
    allowed = folders | items | {"Back"}
    instruction = (
        " The Library has folders "
        + ", ".join(sorted(folders))
        + ". Inside each folder are items and Back to return to Library. Possible items across all folders: "
        + ", ".join(sorted(items))
        + ". If in a different folder first use Back. "
        + (
            "Give the complete path from this screenshot to the desired item, one to three button labels separated by >. Include the final item."
            if plan
            else "Give only the next visible button label to click. One label."
        )
        + " Use exact capitalization. No explanation. If impossible return NONE."
    )
    path = ()
    expected = None
    events = []
    deadline = clock() + 24
    choice = None
    if checker is not None and review is None:
        verdict = await asyncio.to_thread(checker.inspect, goal)
        choice = verdict["choice"]
        if choice is None:
            return ["semantic_" + verdict["reason"]]
    for _ in range(4):
        if epoch != stream.epoch or stream.stopped.is_set():
            return events + ["withdrawn"]
        frame = await stream.grab()
        hits = await ocr.ask(frame)
        screen = heading(hits)
        if epoch != stream.epoch or stream.stopped.is_set():
            return events + ["withdrawn"]
        if not screen or (expected and screen != expected):
            return events + ["unexpected_view"]
        if screen.startswith("Viewing ") and expected == screen and not path:
            current = await stream.confirm()
            if (
                current.differs(frame)
                or epoch != stream.epoch
                or stream.stopped.is_set()
            ):
                return events + ["changed"]
            return events + ["verified"]
        leaf = plan and not events and screen in {"Viewing " + v for v in items}
        if (not leaf and screen not in folders | {"Library"}) or len(events) >= 3:
            return events + ["outside_scope"]
        if not path:
            prompt = instruction
            if leaf:
                prompt += " This is an item page. Back returns directly to Library. To open an item use Back > folder > item, even when reopening it."
            out = await observe(model, stream, frame, goal, prompt)
            if out.get("invalidated"):
                return events + ["changed"]
            if out.get("status", 200) != 200:
                return events + ["provider_error"]
            path = parse_path(out.get("label"), allowed, 3 - len(events) if plan else 1)
            if not path:
                return events + ["abstained"]
            if leaf and (len(path) != 3 or path[0] != "Back" or path[1] not in folders):
                return events + ["invalid_route"]
            if plan and (path[-1] not in items or any(v in items for v in path[:-1])):
                return events + ["invalid_route"]
            if checker is not None:
                if review is not None and choice is None:
                    try:
                        verdict = await asyncio.wait_for(
                            review, max(0, frame.started + 12 - clock())
                        )
                    except asyncio.TimeoutError:
                        return events + ["semantic_timeout"]
                    if epoch != stream.epoch or stream.stopped.is_set():
                        return events + ["withdrawn"]
                    choice = verdict["choice"]
                    if choice is None:
                        return events + ["semantic_" + verdict["reason"]]
                parent = checker.catalog[choice][0]
                route = (
                    [parent, choice]
                    if screen == "Library"
                    else [choice]
                    if screen == parent
                    else ["Back", parent, choice]
                )
                if tuple(path) != tuple(route if plan else route[:1]):
                    return events + ["semantic_conflict"]
        label, *path = path
        if (screen == "Library") != (label in folders):
            return events + ["invalid_transition"]
        pt = target(frame, hits, label)
        if pt is None:
            return events + ["missing_or_ambiguous"]
        expected = (
            "Library"
            if label == "Back"
            else label
            if label in folders
            else "Viewing " + label
        )
        status = await stream.commit(
            frame, pt, epoch, whole=True, ttl=min(12, deadline - frame.started)
        )
        events.append(status)
        if status != "sent":
            return events
        if settle and label in folders and path:
            await asyncio.sleep(settle)
    return events + ["limit"]
