# MOSS-VL-Realtime on TPU

The [screen experiment](SCREEN.md) runs the complete checkpoint on a fixed-size browser input. It includes the vision tower, decoder, cache branching and local action replay.

## Layer-level checks

The standalone check.py suite is a dense JAX correctness reference for one cross-attention decoder layer. It accepts already encoded visual features, including a separator at the end of each frame. It does not encode screenshots, generate text, execute GUI actions, or run the complete checkpoint. The CPU suite uses synthetic inputs and weights. The checkpoint suite uses trained weights and synthetic inputs. No CUDA extension is required.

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

## Replaying trained layers

The cross layers are contained in shards 1 through 4. The fifth shard is unnecessary for the following test. Keep weights outside version control. Use the metadata and shell variables above, with safetensors 0.5.3, JAX 0.4.38 on TPU and PyTorch 2.6.0 on the host.

```sh
for i in 1 2 3 4; do
  hf download "$repo" "model-0000${i}-of-00005.safetensors" \
    --revision "$rev" --local-dir /tmp/skylab-moss-checkpoint
done
python -B check.py --torch --require-tpu \
  --checkpoint /tmp/skylab-moss-checkpoint \
  --layers 2 6 10 14 18 22 26 30 34 38 42 46
```

The CLI checks the SHA-256 of each required shard before loading. Each layer uses 13 BF16 tensors converted to float32 for arithmetic. We compare three segments against one dense pass and a separate host PyTorch SDPA implementation. Each layer receives the same seeded random features. They are evaluated independently. No upstream model code executes during checkpoint loading.

The streaming check starts with 16 K/V slots filled with a sentinel. The first segment uses seven visual entries. The next three entries become visible after the second image placeholder. A text-only step reuses the same buffer shape. The test checks the padding, cursor, cached values and rejection of a seven-entry append with only six slots remaining. Changing frame two must preserve the first five rows exactly while affecting the suffix. The K/V capacity stays fixed, but new text and vision shapes can still trigger compilation. Attention is dense over the entire bucket.

Remaining checks include real image features and learned separators, activations captured from upstream, end-to-end logits, and action changes during a single generation. The separate screen runner implements the remaining layers. Layer parity alone cannot establish task accuracy or real-time performance.

### Device results

The [12-layer run](../results/moss-fixed.json) used a TPU v6e and seed 42. Layers 2 through 42 passed all comparisons. Layer 46 passed the streaming and masking checks, then failed the PyTorch float32 comparison on 2 of 32,768 entries. Maximum absolute error was 0.000030517578 against a preselected limit of 0.000030 and zero relative tolerance. The test exits unsuccessfully on this result. To diagnose it, repeat the command with `--layers 46 --diagnose` and just shard 4 plus the metadata. This additionally measures both float32 implementations against PyTorch float64 before applying the same tolerance.

In the layer 46 repeat, TPU float32 differed from the float64 reference by at most 0.000025790. Host float32 differed from that reference by up to 0.000046296, with two entries above the limit. The direct float32 mismatch reproduced. Float64 here is an additional numerical reference and cannot establish upstream model equivalence. Across the 12 layers the largest fixed-cache versus dense discrepancy was 0.000022889. Prefix leakage and padding changes measured zero.

The [live Chromium experiment](LIVE.md) uses this checkpoint with two frames per trial and a calibrated pixel locator. It measures actual button clicks, explicit stops, abstentions, and time to read the resulting browser event log.

The [independent timer benchmark](TIMED.md) moves page changes off the model's token schedule. It also compares three screenshot paths and an experimental headless compositor setting.
