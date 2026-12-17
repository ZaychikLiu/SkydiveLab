"""Frozen SigLIP retrieval on synthetic button crops, with paired absent goals.

Run: python3 tpu_model.py --cache /tmp/skydive-siglip
Requires JAX, numpy, pillow, safetensors, tokenizers. The default requires TPU.
--cpu is for offline parity checks. Downloads only the two SHA-verified files
below from https://huggingface.co/google/siglip-base-patch16-224 if missing.
No browser, screen capture, training, API key, or custom model code involved.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np
import PIL
from PIL import Image, ImageDraw
from safetensors.numpy import load_file
from tokenizers import Tokenizer

MODEL = "google/siglip-base-patch16-224"
REV = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
HASHES = {
    "model.safetensors": "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8",
    "tokenizer.json": "c6e405cb7c670d56636a9402c81023a55bc6c3c53d89cf02b92f5c5005bfe920",
}
# No image contains text. Object names are used only in the literal control.
GOALS = {
    "camera": "take a photo",
    "magnifying glass": "search for a file",
    "trash can": "delete an item",
    "padlock": "secure my account",
    "house": "return to the home page",
    "envelope": "read incoming email",
    "heart": "like a post",
    "musical notes": "listen to music",
}
# Background, button, glyph, glyph scale, stroke. The first style is calibration only.
STYLES = {
    "light": ("#e8ecf2", "#ffffff", "#20242a", 1.0, 9),
    "dark": ("#0b1018", "#223044", "#f2f6ff", 1.0, 9),
    "compact": ("#dfe8f3", "#ffffff", "#2b4164", 0.68, 8),
    "blue": ("#ebefff", "#265ad6", "#ffffff", 0.86, 13),
}


def fetch(folder, name):
    path = folder / name
    source = path if path.exists() else path.with_suffix(".partial")
    if not path.exists():
        url = f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}"
        with urllib.request.urlopen(url, timeout=120) as reply, source.open("wb") as f:
            shutil.copyfileobj(reply, f, length=1024 * 1024)
    digest = hashlib.sha256()
    with source.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != HASHES[name]:
        raise ValueError(f"Unexpected SHA256 for {name}")
    if source != path:
        source.replace(path)
    return str(path)


def icon(name, style):
    bg, tile, ink, scale, stroke = style
    image = Image.new("RGB", (224, 224), bg)
    d = ImageDraw.Draw(image)
    d.rounded_rectangle((10, 10, 213, 213), radius=35, fill=tile)
    w = round(stroke * scale)

    def coords(*xy):
        return tuple(round(112 + (x - 112) * scale) for x in xy)

    def line(*xy):
        d.line(coords(*xy), fill=ink, width=w, joint="curve")

    def box(*xy):
        d.rounded_rectangle(coords(*xy), radius=w, outline=ink, width=w)

    if name == "camera":
        box(44, 70, 180, 165)
        line(80, 71, 90, 53, 134, 53, 144, 71)
        d.ellipse(coords(82, 87, 142, 147), outline=ink, width=w)
    elif name == "magnifying glass":
        d.ellipse(coords(46, 46, 143, 143), outline=ink, width=w)
        line(128, 128, 179, 179)
    elif name == "trash can":
        line(48, 67, 176, 67)
        line(88, 65, 88, 49, 136, 49, 136, 65)
        line(64, 68, 74, 175, 150, 175, 160, 68)
        for x in (97, 127):
            line(x, 88, x, 153)
    elif name == "padlock":
        d.arc(coords(75, 42, 149, 125), 180, 360, fill=ink, width=w)
        for x in (79, 145):
            line(x, 82, x, 99)
        box(55, 92, 169, 178)
        line(112, 122, 112, 150)
    elif name == "house":
        line(39, 107, 112, 45, 185, 107)
        line(59, 89, 59, 173, 97, 173, 97, 128, 127, 128, 127, 173, 165, 173, 165, 89)
    elif name == "envelope":
        box(41, 61, 183, 163)
        line(44, 66, 112, 121, 180, 66)
    elif name == "heart":
        t = np.linspace(0, 2 * np.pi, 150)
        x = 112 + 4.2 * 16 * np.sin(t) ** 3
        y = 104 - 4.2 * (
            13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
        )
        d.polygon(coords(*np.stack((x, y), axis=1).ravel()), fill=ink)
    elif name == "musical notes":
        line(88, 157, 88, 65, 168, 47, 168, 138)
        line(88, 84, 168, 66)
        for x, y in ((68, 157), (148, 138)):
            d.ellipse(coords(x - 23, y - 17, x + 23, y + 17), fill=ink)
    else:
        raise ValueError(name)
    return np.asarray(image)


def data(tokenizer_file):
    tokenizer = Tokenizer.from_file(tokenizer_file)
    tokenizer.enable_padding(length=64, pad_id=1, pad_token="</s>")
    prompts = [f"an icon to {goal}" for goal in GOALS.values()]
    prompts += [f"{name} icon" for name in GOALS]
    ids = np.asarray([s.ids for s in tokenizer.encode_batch(prompts)], dtype=np.int32)
    pixels = np.stack(
        [[icon(name, style) for name in GOALS] for style in STYLES.values()]
    )
    return pixels, ids, prompts


def parameters(weights):
    # Stack like-shaped layers for lax.scan instead of unrolling 24 blocks.
    w = load_file(weights)
    for mode in ("text", "vision"):
        prefix = mode + "_model.encoder.layers."
        keys = [key[len(prefix) + 2 :] for key in w if key.startswith(prefix + "0.")]
        w[mode] = {
            key: np.stack([w.pop(f"{prefix}{i}.{key}") for i in range(12)])
            for key in keys
        }
    return w


def dense(x, w, key):
    return x @ w[key + ".weight"].T + w[key + ".bias"]


def norm(x, w, key):
    u = x - x.mean(-1, keepdims=True)
    z = u * jax.lax.rsqrt((u * u).mean(-1, keepdims=True) + 1e-6)
    return z * w[key + ".weight"] + w[key + ".bias"]


def attend(q, k, v):
    def heads(x):
        return x.reshape(len(x), -1, 12, 64).transpose(0, 2, 1, 3)

    a = jax.nn.softmax((heads(q) @ heads(k).swapaxes(-1, -2)) / 8, axis=-1)
    return (a @ heads(v)).transpose(0, 2, 1, 3).reshape(q.shape)


def mlp(x, w, prefix):
    h = jax.nn.gelu(dense(x, w, prefix + "mlp.fc1"), approximate=True)
    return dense(h, w, prefix + "mlp.fc2")


def block(x, w):
    h = norm(x, w, "layer_norm1")
    q, k, v = [dense(h, w, f"self_attn.{key}_proj") for key in "qkv"]
    x = x + dense(attend(q, k, v), w, "self_attn.out_proj")
    return x + mlp(norm(x, w, "layer_norm2"), w, ""), None


def logits(w, images, ids):
    # SigLIP attends to all 64 positions, including EOS padding, pooling the last.
    t = w["text_model.embeddings.token_embedding.weight"][ids]
    t += w["text_model.embeddings.position_embedding.weight"]
    t, _ = jax.lax.scan(block, t, w["text"])
    t = dense(norm(t[:, -1], w, "text_model.final_layer_norm"), w, "text_model.head")

    x = images.astype(jnp.float32) / 127.5 - 1
    x = (
        x.reshape(-1, 14, 16, 14, 16, 3)
        .transpose(0, 1, 3, 5, 2, 4)
        .reshape(-1, 196, 768)
    )
    stem = "vision_model.embeddings."
    x = x @ w[stem + "patch_embedding.weight"].reshape(768, -1).T
    x = x + w[stem + "patch_embedding.bias"] + w[stem + "position_embedding.weight"]
    x, _ = jax.lax.scan(block, x, w["vision"])
    x = norm(x, w, "vision_model.post_layernorm")
    head = "vision_model.head."
    attn = head + "attention."
    probe = jnp.broadcast_to(w[head + "probe"], (len(x), 1, 768))
    qw, kw, vw = jnp.split(w[attn + "in_proj_weight"], 3)
    qb, kb, vb = jnp.split(w[attn + "in_proj_bias"], 3)
    y = attend(probe @ qw.T + qb, x @ kw.T + kb, x @ vw.T + vb)
    y = dense(y, w, attn + "out_proj")
    y = (y + mlp(norm(y, w, head + "layernorm"), w, head))[:, 0]
    y /= jnp.linalg.norm(y, axis=1, keepdims=True)
    t /= jnp.linalg.norm(t, axis=1, keepdims=True)
    return (t @ y.T) * jnp.exp(w["logit_scale"]) + w["logit_bias"]


def evaluate(scores):
    # Present: hold out one distractor. Absent: replace target with that distractor.
    # Threshold is fitted only to the light style, then frozen for the other three.
    n = len(GOALS)
    truth = np.arange(n)
    present = scores.copy()
    absent = scores.copy()
    present[:, truth, (truth + 1) % n] = -np.inf
    absent[:, truth, truth] = -np.inf
    hit = present.argmax(-1) == truth
    pos, neg = present.max(-1), absent.max(-1)

    def correct(threshold):
        return (hit & (pos >= threshold)).sum(1) + (neg < threshold).sum(1)

    thresholds = [float("-inf"), *sorted(set(pos[0]) | set(neg[0])), float("inf")]
    threshold = max(thresholds, key=lambda t: correct(t)[0])
    keep = pos[1:] >= threshold
    reject = neg[1:] < threshold
    return dict(
        calibration_logit=float(threshold)
        if np.isfinite(threshold)
        else str(threshold),
        heldout_present=int(keep.size),
        heldout_absent=int(reject.size),
        forced_correct=int(hit[1:].sum()),
        forced_absent_false_accepts=int(reject.size),
        gated_correct=int((hit[1:] & keep).sum()),
        gated_present_rejects=int((~keep).sum()),
        gated_present_wrong=int((~hit[1:] & keep).sum()),
        gated_absent_false_accepts=int((~reject).sum()),
        per_style_forced_correct=hit.sum(1).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/skydive-siglip"))
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    devices = jax.local_devices(backend="cpu" if args.cpu else "tpu")
    count = 4 if len(devices) >= 4 else 1
    args.cache.mkdir(parents=True, exist_ok=True)
    images, ids, prompts = data(fetch(args.cache, "tokenizer.json"))
    weights = parameters(fetch(args.cache, "model.safetensors"))
    jax.config.update("jax_default_matmul_precision", "highest")
    # One style per TPU on a 4-device host. A single-device run uses all crops.
    images = images.reshape(count, -1, 224, 224, 3)
    run = jax.pmap(logits, in_axes=(None, 0, None), devices=devices[:count])

    def predict():
        start = time.monotonic()
        result = np.asarray(run(weights, images, ids))
        elapsed = round((time.monotonic() - start) * 1000)
        return result.transpose(0, 2, 1).reshape(4, 8, 16).transpose(0, 2, 1), elapsed

    scores, first_ms = predict()
    repeat, repeat_ms = predict()
    if not np.isfinite(scores).all() or not np.allclose(scores, repeat, atol=1e-4):
        raise ValueError("Invalid or unstable logits")
    semantic, literal = np.split(scores, 2, axis=1)
    report = dict(
        model=MODEL,
        revision=REV,
        sha256=HASHES,
        jax=jax.__version__,
        pillow=PIL.__version__,
        backend=devices[0].platform,
        device=devices[0].device_kind,
        devices_used=count,
        first_call_ms=first_ms,
        repeat_call_ms=repeat_ms,
        timing="32 crops, including host transfers; first call includes compilation",
        styles=list(STYLES),
        calibration_style="light",
        columns=list(GOALS),
        prompts=prompts,
        semantic=evaluate(semantic),
        literal=evaluate(literal),
        shifted_goal_control=evaluate(np.roll(semantic, 1, axis=1)),
        logits_by_style_prompt_icon=scores.astype(float).round(5).tolist(),
    )
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
