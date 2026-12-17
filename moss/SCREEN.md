# Can the next frame change an action in the middle of a response?

The fixture renders four 640×384 screens in an offline Chromium context. Each shows one heading and the same four buttons. Only the heading changes. The controller gets PNG bytes, the same prompt in every trial, and timestamps. No OCR labels, DOM text, target IDs or grading feedback enter the network.

## How the comparison works

1. Process the prompt and frame at time zero. Take the highest-scoring token over the entire vocabulary.
2. Keep the first frame's 241 visual entries and the text KV. Branch from this exact state. One branch consumes just the generated token. The other four each consume that token followed by the same timestamped frame wrapper at one second. Only the pixels differ between these four branches. Each call appends 241 entries without repeating prefill.
3. Record the next greedy token and the four letter logits. The click test accepts only a single A, B, C or D after whitespace removal. Other tokens mean abstention, even when the four-way ranking is correct. A short continuation is retained for diagnosis and never rescored as the first token.
4. For each initial screen, one branch repeats it and three change it. Compare the 12 changes to the corresponding repeated-frame branch. A paired recovery requires that the repeated branch followed the first heading and that the new branch followed the second. For A→A and A→B also replay the entire sequence, including the same generated token, to compare cached and full next-token scores.
5. Recreate the target page locally, require a matching screenshot hash, dispatch a coordinate click for accepted tokens and read the actual clicked label. This is an offline replay. The simulator supplies known button geometry. It tests selection and timing of a decision, without testing general pixel grounding or a live remote desktop.

The four screen designs are reused across branches. The 16 outcomes form a dependent matrix, not 16 independent tasks. The timestamps specify model input, not wall-clock arrival. Time measurements include dispatch, transfers and any first-use compilation. This implementation synchronizes after each visual encode and sends each decoder layer separately. It is a reference for correctness.

## Reproduce

Run in this directory. Use the project's browser dependencies and installed Chrome on the capture and replay host. Never mix private screenshots into this fixture.

```sh
python screens.py frames
```

Copy the four PNG files to the accelerator worker. Install JAX with matching TPU support, NumPy, Pillow 11.3.0, safetensors 0.5.3 and tokenizers 0.22.2. Fetch the [public checkpoint](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime/tree/44c06696c7436d8b9f7dd0f21d5042c49218552c) outside the repository. Allow space for all five weight shards. The loader checks all SHA-256 digests and the tensor index before inference. It does not import code from the checkpoint.

```sh
hf download OpenMOSS-Team/MOSS-VL-Realtime \
  --revision 44c06696c7436d8b9f7dd0f21d5042c49218552c \
  --include '*.safetensors' config.json model.safetensors.index.json tokenizer.json \
  --local-dir /tmp/moss
python branch.py /tmp/moss frames > run.log
tail -n 1 run.log > result.json
python score.py result.json
```

Return the JSON to the original machine and replay the clicks.

```sh
python screens.py frames --result result.json
```

For a small independent CPU test, install PyTorch and run `python check_decoder.py`. This checks one synthetic causal layer against PyTorch SDPA, a divergent cache fork, padded positions, and the visual cursor progression 0 → 241 → 482 → 482. A third image must fail at capacity 512. The first full device attempt caught an earlier bug that advanced the cursor by the batch size. The change to count visual entries before batching is covered by this test.

The [upstream vision implementation](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime/blob/44c06696c7436d8b9f7dd0f21d5042c49218552c/modeling_moss_vl.py#L900-L1080) defines the patch positions and the four feature levels used in the merger. The [upstream streaming update](https://huggingface.co/OpenMOSS-Team/MOSS-VL-Realtime/blob/44c06696c7436d8b9f7dd0f21d5042c49218552c/modeling_moss_vl.py#L3149-L3193) specifies the frame wrapper. This experiment uses a fixed initial silence marker and greedy decoding. It does not reproduce the upstream silence sampler or prove numerical equivalence of the complete model.

## First run and protocol correction

The [full checkpoint run](../results/moss-branch.json) generated the response marker on every second frame. The original strict single-token scorer abstained 16 times. Forcing a choice among four logits gave A every time. The diagnostic continuation showed a letter immediately after each marker. The separate `response` parser accepts exactly a single letter, optionally preceded by the marker. This rule was added after inspecting the first run. It never searches a sentence for an answer.

Replaying that second protocol with `python screens.py frames --result result.json --mode response` gave [9 correct browser clicks in 16 trials](../results/moss-clicks.jsonl). Three of four stable cases and six of twelve changed cases succeeded. Repeating the old image would have happened to match the changed target in one of twelve cases. Only three changes had both a correct repeated-frame action and a correct updated action. The first frame alone often elicited A.

The first second-frame call took 3,144 ms in the decoder with compilation. Across the other 15 branches the median of vision plus the initial decoder call was 34.69 ms. That excludes generating the letter after the response marker, browser dispatch, transfer over a network and human interaction. It cannot serve as end-to-end response time. Cached and dense paths chose the same response marker for the two replay probes, but maximum logit differences reached 0.047. These mixed-precision paths have no established full-model equivalence tolerance.

## Follow-up controls

`python branch.py /tmp/moss frames --sweep` prints four JSON objects on lines beginning with `{`. The two prompts run with either the entire visible visual history or only the 241 latest entries. In the latter mode each query has its own visibility window. Tokens before the second image still see the first, while the second image placeholder and subsequent tokens can directly attend only to the second image. The previous text KV is retained. This intervention can remove useful context along with stale evidence. It changes the model's attention mask at inference time. The prompt and mask sweep is exploratory and reuses the same four images.

### What changed

[Device sweep](../results/moss-sweep.json) and [Chrome replay of the final row](../results/moss-latest-clicks.jsonl), using the response parser. The first row repeats the original setup on the same screens.

| Prompt | Visual attention | First token | Stable /4 | Changed /12 | Paired recoveries /12 | Abstentions /16 |
|---|---|---|---:|---:|---:|---:|
| Original | All | response | 3 | 6 | 3 | 0 |
| Original | Latest | response | 3 | 8 | 5 | 0 |
| Short | All | silence | 1 | 8 | 3 | 3 |
| Short | Latest | silence | 1 | 12 | 3 | 3 |

The short prompt has no system message, no list of alternatives and fewer instructions. The prompt comparison cannot separate these factors. The strongest change score starts from a silence marker. Its three abstentions were all on unchanged screens. Production silence handling may wait for a new frame. This row therefore shows response after silence. It cannot establish interruption after committing to an action. With a response already started, changing attention alone improved the change count from six to eight. The model had emitted a control token, not an action letter. Testing intervention later in a multi-token command and on unseen screens remains essential.

For the final replay use the fourth JSON object from the sweep as the input to `screens.py --mode response`. Stable tasks require a click even if the model prefers silence. No fallback to the first frame or to the highest letter logit was used.
