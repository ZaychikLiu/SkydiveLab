# MOSS-VL-Realtime cross-layer port

This is a dense JAX correctness reference for one cross-attention decoder layer. It accepts already encoded visual features, including a separator at the end of each frame. It does not encode screenshots, generate text, execute GUI actions, or run the complete checkpoint. All numerical checks below use synthetic inputs and synthetic weights. No CUDA extension is required.

## Reproduce

Run these commands from this directory with JAX and NumPy installed. The second command adds an independent PyTorch SDPA comparison. The third deliberately fails if JAX falls back to CPU. Use it inside a provisioned TPU environment.

```sh
python3 -B check.py
python3 -B check.py --torch
python3 -B check.py --require-tpu
```

Local CPU check with JAX 0.6.2 and PyTorch 2.5.1, seed 42, float32, absolute tolerance 0.00003

| Comparison | Maximum absolute error |
| --- | ---: |
| GQA vs sliced NumPy softmax, 32 query heads and 8 KV heads | 9.54e-7 |
| XRoPE vs NumPy complex rotation, positions 0 through 79 sampled | 6.05e-6 or less |
| Gated layer vs PyTorch, hidden size 512, 4 query heads and 1 KV head | 1.32e-6 or less |
| Three decode segments vs one full call | 8.35e-7 or less |
| Cached K and V, masked identity, and dependence on unseen frames | 0 |

The split check appends a second image after a generated token, then runs a text-only step. Flipping the sign of the second image must change the visible suffix and leave earlier rows identical. These tolerances do not establish accuracy at long positions or with BF16. Trigonometric argument reduction and matrix precision need separate validation there.

## Semantics checked against the source

- [CUDA mask](https://github.com/OpenMOSS/MOSS-VL/blob/ca4768a17e3aa9bc2e2f60f46f31e00b8c377c24/third_party/flash-attention-src/hopper/mask.h#L167-L182) and [PyTorch reference](https://github.com/OpenMOSS/MOSS-VL/blob/ca4768a17e3aa9bc2e2f60f46f31e00b8c377c24/third_party/flash-attention-src/hopper/cross_kv_boundary_test_utils.py#L10-L34) use an exclusive prefix length for each query. Key column `j` is visible when `j < clip(boundary, 0, K)`. Empty rows yield zero attention. Both residual updates are masked, including the MLP. The Hugging Face path builds an expanded dense mask. Our code derives the equivalent prefix for unpadded causal frame visibility.
- [Realtime segment positions](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime/blob/44c06696c7436d8b9f7dd0f21d5042c49218552c/modeling_moss_vl.py#L2914-L3010) use a merged grid of height H and width W. At logical position p, the patch at row y and column x gets `(p,p+y,p+x)`. The separator and image placeholder both take position `p+max(H,W)` on all axes. The visible prefix grows by `H*W+1` at that placeholder. An absolute timestamp is represented in the frame wrapper text. It is not directly the rotary coordinate.
- [Interleaving](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime/blob/44c06696c7436d8b9f7dd0f21d5042c49218552c/modeling_moss_vl.py#L460-L495) assigns THW repeatedly to frequency indices 0–59 and T to indices 60–63. Each index i pairs channels i and i+64, with inverse frequency `5000000 ** (-i/64)`. The [cross layer](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime/blob/44c06696c7436d8b9f7dd0f21d5042c49218552c/modeling_moss_vl.py#L641-L678) normalizes Q and K, rotates each new K once, and caches rotated K and unrotated V.
- [Decode update](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime/blob/44c06696c7436d8b9f7dd0f21d5042c49218552c/modeling_moss_vl.py#L3170-L3408) places the just-generated token before drained prompts and timestamped image wrappers. Feed already tokenized segments to `layout`. It expects one still image per placeholder and returns text coordinates, new vision coordinates, prefix lengths, and the next logical position. Physical cache offsets count actual tokens, independently of logical rotary position.

## Checkpoint plan

The [official checkpoint](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime/tree/44c06696c7436d8b9f7dd0f21d5042c49218552c) and [source](https://github.com/OpenMOSS/MOSS-VL/tree/ca4768a17e3aa9bc2e2f60f46f31e00b8c377c24) declare Apache-2.0. See the [technical report](https://arxiv.org/abs/2608.15045). No upstream weights are redistributed here.

Use the Hugging Face CLI to fetch only metadata first. The audit checks SHA-256 for both files, all 156 cross-layer names, and the mapping into shards. It does not check tensor bytes.

```sh
repo=OpenMOSS-Team/MOSS-VL-Realtime
rev=44c06696c7436d8b9f7dd0f21d5042c49218552c
hf download "$repo" config.json model.safetensors.index.json --revision "$rev" --local-dir /tmp/skylab-moss-checkpoint
python3 -B mapping.py /tmp/skylab-moss-checkpoint
```

For a future real-weight comparison, fetch shard 1 alone for layer 2. All five shards together contain 22,672,742,416 tensor bytes according to the index. Keep them outside version control.

```sh
hf download "$repo" model-00001-of-00005.safetensors --revision "$rev" --local-dir /tmp/skylab-moss-checkpoint
```

1. With safetensors and JAX installed, call `mapping.load_layer("/tmp/skylab-moss-checkpoint", 2)`. It strips the layer prefix, validates shapes and BF16, and keeps the original output-by-input matrices. The JAX layer transposes during multiplication. The real-weight loader remains unverified. A file from the correct repository revision is required.
2. Compare identical captured input activations from a trusted upstream run at layer 2, with hidden size 4096, intermediate size 12288, 32 Q heads, 8 KV heads and 128 channels per head. Check post-norm projections, rotated keys, both gates, and logits downstream separately. Repeat for indices 6, 10, …, 46. The learned `model.separator_token` belongs in the visual sequence before projection.
3. Port visual patch embedding, the visual tower and merger, text embedding, the other 36 self-attention layers, final norm and untied output head separately. Verify processor tokenization and image resizing. Compare full replay against the upstream implementation before measuring any task.
4. For TPU serving replace concatenation with fixed-capacity cache buckets and a checked write offset. Bucket text and image shapes, mask padded queries and keys, and reject overflow before update. The current dense scores consume memory proportional to query length times visual length. A tiled kernel needs a fresh parity test against this reference. Neither the dense implementation nor its CPU timing establishes realtime performance.
