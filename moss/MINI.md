# Clicking from pixels on five MiniWoB++ tasks

This diagnostic uses the [upstream HTML and scoring code](https://github.com/Farama-Foundation/MiniWoB-plusplus/tree/63ef788082fc5f51bd8f134ff8135831f6621457/miniwob/html) in an offline Playwright browser. It is a subset with a custom driver. Do not compare the aggregate with full-suite agent results.

## Protocol

Use the test data mode and numeric seeds. Start the native episode timer after browser navigation, with model compilation warmed up outside the episode. The browser viewport is 500 by 320. The policy receives the top-left 160 by 210 RGB crop. A connected-component detector searches below the instruction band for dark rectangular borders. With `--refine` it also detects separate light-grey interiors so two touching buttons can still be separate candidates. Move the pointer outside the crop before each episode in that mode. Both controls use the same detector.

The left part of the model input shows the screenshot, the right part shows up to eight labeled crops of candidate regions. The prompt includes the last choice if its rectangle still exists. Each decision starts with a fresh model state. Skip up to three marker or whitespace tokens, then choose the highest-scoring valid letter. This forces a choice even when unconstrained generation would stay silent. The runner excludes the immediately preceding rectangle. In a two-button sequence with both boxes detected, the second choice is therefore forced. This evaluates initial grounding and browser execution, with no evidence of learned long-horizon planning or mid-decode interruption.

The controls choose the first remaining rectangle in reading order or sample uniformly from the remaining rectangles with a seeded generator. All three policies click the center of the selected rectangle. Stop after three clicks, when no valid option remains, or when the native task ends. Count only terminal raw reward 1 as success. Preserve unfinished attempts as failures, keeping their raw and time-discounted rewards null. A detector may propose text inputs or fail to split overlapping buttons. The task name, DOM, reward and seed are unavailable to the model.

## Reproduction

Use the [MOSS checkpoint](SCREEN.md) and its pinned tokenizer. The TPU host uses Python 3, JAX TPU 0.4.38, NumPy below 2.3, SciPy, Pillow 11.3.0, tokenizers 0.22.2, safetensors 0.5.3 and Playwright 1.51.0 with Chromium headless shell. System fonts and browser revisions can affect the pixels.

```sh
git clone https://github.com/Farama-Foundation/MiniWoB-plusplus.git upstream
git -C upstream checkout 63ef788082fc5f51bd8f134ff8135831f6621457
python -m playwright install chromium --only-shell
root=upstream/miniwob/html/miniwob
python moss/mini.py "$root" --refine
python moss/mini.py "$root" --refine --checkpoint "$CHECKPOINT" \
  --start 100 --count 24 > run.log
python moss/mini_score.py run.log 100 24
```

The scorer checks completeness, matching first images and proposals, action legality, logged choices and terminal rewards. These consistency checks cannot authenticate the event log itself. For external evaluation, rerun the browser under evaluator control.

## First run

[Full log](../results/mini-base.jsonl), Chromium 134.0.6998.35, TPU v4. Seeds 100 through 123, with refinement. The first trial for each episode has identical RGB hashes and proposals across policies. The two tasks involving ONE and TWO use the same layout generator, so their scores are correlated.

| Task | First | Random | MOSS |
|---|---:|---:|---:|
| click-test | 24 | 24 | 24 |
| click-test-2 | 10 | 12 | 11 |
| click-button-sequence | 10 | 12 | 11 |
| click-color | 7 | 2 | 8 |
| click-button | 18 | 15 | 14 |
| Total out of 120 | 69 | 65 | 68 |

The model selected B on all 48 initial decisions involving ONE and TWO. On the 24 single-button trials the detector found a single option. Median time per dispatched model action was 151 ms, including capture. This run used three decimal places for logits. The current runner preserves full precision and logs the local and aligned scores separately.

## Rotating candidate labels

Keep the screenshot on the left unchanged. Show each candidate under each letter once by cyclically shifting the crops. Remap the remembered click to that view's letter. Undo the shift on the logits before averaging them, then dispatch one action. This changes only presentation to the model, with no extra information from the browser. The extra passes can also change response markers. This is an exploratory test of sensitivity to position.

```sh
python moss/mini.py "$root" --refine --rotate --checkpoint "$CHECKPOINT" \
  --start 100 --count 40 > rotation.log
python moss/mini_score.py rotation.log 100 40 --rotate
```

[All 800 episodes](../results/mini-rotate.jsonl). The scorer checks each cyclic permutation and its mean in addition to the initial observations. The 360 first images shared with the first experiment matched byte-for-byte by RGB digest.

| Seeds | Episodes per policy | First | Random | MOSS | Rotated |
|---|---:|---:|---:|---:|---:|
| 100–123, reused | 120 | 69 | 65 | 68 | 67 |
| 124–139, new | 80 | 47 | 43 | 44 | 41 |
| All | 200 | 116 | 108 | 112 | 108 |

On reused seeds B went from 48/48 to 27/48 first choices on the two numbered-button tasks. The change did not improve aggregate accuracy. On the new seeds alone, rotation got 0/16 color tasks and 13/16 mixed button tasks versus 3/16 and 11/16 for one view. Median per-click time across both splits rose from 151 to 233 ms, with P95 rising from 285 to 442 ms. This excludes episodes with no dispatched action from latency only. Run order was fixed. Keep rotation optional. These results do not establish superiority over either simple control.
