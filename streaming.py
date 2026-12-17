"""Opt-in OpenCode Go SSE. Each decision reads one synthetic page image."""

import asyncio
import base64
import json
import os
import uuid

from runtime import clock

URL = "https://opencode.ai/zen/go/v1/chat/completions"


class OutputLimit(ValueError):
    """No action may be taken from a length-truncated completion."""


async def decode(lines, first):
    """Expose progress but never act on a partial label."""
    answer = ""
    finish = None
    async for raw in lines:
        if len(raw) > 65536:
            raise ValueError("oversized response line")
        line = raw.decode().strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            raise ValueError("unexpected SSE field")
        data = line[5:].strip()
        if data == "[DONE]":
            if finish == "length":
                raise OutputLimit("output limit reached")
            if finish != "stop" or not answer.strip():
                raise ValueError("missing complete answer")
            return answer.strip()
        obj = json.loads(data)
        if "error" in obj:
            raise ValueError("upstream error")
        choices = obj["choices"]
        if choices == [] and "usage" in obj:
            continue
        if len(choices) != 1 or choices[0].get("index", 0) != 0 or finish is not None:
            raise ValueError("unexpected choices")
        part = choices[0]
        delta = part["delta"]
        if any(delta.get(k) for k in ("tool_calls", "function_call", "refusal")):
            raise ValueError("unexpected action")
        piece = delta.get("content") or ""
        if piece and not answer:
            first()
        answer += piece
        if len(answer) > 128:
            raise ValueError("label too long")
        finish = part.get("finish_reason")
    raise ValueError("truncated response")


class Streaming:
    def __init__(self, model, *, max_tokens=128):
        self.max_tokens = max_tokens
        self.model = model
        self.session_id = str(uuid.uuid4())
        self.first = asyncio.Event()
        self.trace = []

    async def __aenter__(self):
        import aiohttp

        self.http = aiohttp.ClientSession(
            trust_env=True, timeout=aiohttp.ClientTimeout(total=18)
        )
        return self

    async def __aexit__(self, *exc):
        await self.http.close()

    async def ask(self, frame, goal, *, instruction=None):
        start = clock()
        row = dict(seq=frame.seq, first_ms=None, state="pending")
        self.trace.append(row)

        def elapsed():
            return round((clock() - start) * 1000)

        def first():
            row["first_ms"] = elapsed()
            self.first.set()

        payload = dict(
            model=self.model,
            stream=True,
            max_tokens=self.max_tokens,
            thinking={"type": "disabled"},
            messages=[
                dict(
                    role="user",
                    content=[
                        dict(
                            type="text",
                            text=goal
                            + (
                                instruction
                                or " Return only the exact full label of the next visible button to click, or NONE. No explanation."
                            ),
                        ),
                        dict(
                            type="image_url",
                            image_url=dict(
                                url="data:image/png;base64,"
                                + base64.b64encode(frame.png).decode()
                            ),
                        ),
                    ],
                )
            ],
        )
        headers = {
            "User-Agent": "SkydiveLab-UI-Test-Agent/0.1",
            "x-opencode-session": self.session_id,
            "Authorization": "Bearer " + os.environ["OPENCODE_GO_API_KEY"],
        }
        try:
            async with self.http.post(
                URL, json=payload, headers=headers, allow_redirects=False
            ) as response:
                row["status"] = response.status
                if response.status != 200:
                    row["state"] = "http_error"
                    return {"status": response.status}
                label = await decode(response.content, first)
                row["state"] = "complete"
                return dict(label=None if label.upper() == "NONE" else label)
        except asyncio.CancelledError:
            row["state"] = "cancelled"
            raise
        except Exception as exc:
            row["state"] = type(exc).__name__
            return {"status": 502}
        finally:
            row["elapsed_ms"] = elapsed()
