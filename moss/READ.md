# Reading an instruction before choosing coordinates

For the historical runs below use [commit 13c62c0](https://github.com/ZaychikLiu/SkydiveLab/tree/13c62c0cada31dbf87377e501e656dfa9f346123). Current code [rejects conflicting labels and removes elimination](../LABELS.md#conflicting-evidence-on-miniwob).

In our [letter-choice test](MINI.md), a model selected the second option on 48 consecutive two-button episodes. Here it sees just the instruction strip, enlarged to 640 by 200 on a white canvas. It can generate up to 24 tokens, with no list of possible answers. The rest of the controller is deliberately simple.

We run all five previous tasks and add **click-option**, a radio form with random strings followed by a Submit button. The test uses [MiniWoB++ at 63ef788](https://github.com/Farama-Foundation/MiniWoB-plusplus/tree/63ef788082fc5f51bd8f134ff8135831f6621457/miniwob/html/miniwob). The evaluator starts each test-mode episode with a numeric seed. It reads the native terminal state and raw reward. Only a terminal 1 counts. No proposal, no click or an unfinished episode stays in the denominator.

## Static comparison

The policy receives the 160 by 210 pixel crop. The top 50 rows contain the task. The detector looks for rectangles, button interiors and small radio outlines below it. All policies avoid exact previously clicked boxes. The state remembers coordinates only, so a selected radio that changes its outline can become a new candidate.

- **first** takes the first available region in reading order.
- **ocr** uses Tesseract for both the instruction and the labels.
- **moss** uses [MOSS-VL-Realtime](SCREEN.md) on a TPU to transcribe the instruction. Tesseract still reads the control labels on the CPU host.

The two readers share a rule that considers instruction words in order after skipping a short list of common verbs and function words. It matches each to the closest OCR label with a similarity ratio of at least 0.55. Named CSS colors and a directly sampled square in the instruction can select by RGB. A sole remaining candidate is a fallback even if no text matches. Consequently the single-button task, some swatches and the second click of a two-button sequence can succeed without language understanding. The runner is specialized for this benchmark and has no authority over a user desktop.

Run order rotates by seed. The model warms up once before timing. Time per dispatched action includes screenshot, recognition, selection, terminal check and browser click. Episodes with no click contribute to the success denominator only. The static experiment takes a new screenshot before each decision. It does not monitor changes during inference.

## Reproduction

Use the checkout, browser, Python environment and checkpoint from [the earlier setup](MINI.md). Add the English [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast/blob/main/eng.traineddata) model. The reader verifies its SHA-256 before loading it. Run from the repository root.

```sh
python -m pip install tesserocr==2.8.0
mkdir -p tessdata
curl -fsSL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata \
  -o tessdata/eng.traineddata
root=upstream/miniwob/html/miniwob
python moss/read.py "$root" tessdata --checkpoint "$CHECKPOINT" \
  --start 200 --count 24 > reading.log
grep '^{' reading.log > reading.jsonl
python moss/read_score.py reading.jsonl 200 24
```

Without a checkpoint the script exercises the two CPU policies only. The score checker requires all three. The evaluator verifies matching initial screenshots and candidate rectangles, coordinates within bounds, record completeness, browser version and terminal rewards. Logs are useful for replay and cannot prove their own authenticity.

## Separate moving-layout experiment

[120 local trials](../results/mini-moving.jsonl) use macOS Chrome 159.0.8154.59 and the OCR policy only. These trials modify the layout and are excluded from the static comparison. Run with the same data and OCR model.

```sh
python moss/moving.py "$root" tessdata --channel chrome > moving.jsonl
python moss/moving_score.py moving.jsonl 300 10
```

For click-test-2, click-button-sequence and click-color, a browser timer fires after a requested 12 ms following the first screenshot. It either leaves the page unchanged or moves each existing control to its neighbor's original position with a CSS transform. This preserves the click listeners and deliberately makes old coordinates unreliable. The evaluator can access the page. The policy receives only pixels and previous boxes.

Both variants start OCR on a worker thread, capture once after submitting the work and again after getting the answer. The control ignores the extra captures. The guard discards the decision if either capture changed and retries up to twice with the latest pixels. A new frame at the same step is not a new click. The scorer checks that the change appeared in the pixels, browser events happened after the timer, and their coordinates match the dispatched boxes. Both variants still have a gap between the final capture and dispatch. Changes entirely between samples can go unseen.

| Layout | Use guard | Success | Median episode ms |
|---|---|---:|---:|
| Stable | No | 30/30 | 102.5 |
| Stable | Yes | 30/30 | 102.5 |
| Moved | No | 0/30 | 102.5 |
| Moved | Yes | 30/30 | 169 |

Times run from just before the first screenshot to the final browser audit. Failed trials may terminate earlier. The experiment isolates a controller behavior. It does not demonstrate that the language model itself can consume a new image during generation.

## TPU host results

[Static run](../results/mini-read.jsonl), Chromium 134.0.6998.35, TPU v4, seeds 200 through 223. The first 432 episodes used box centers. These seeds differ from the letter-choice experiment. The new detector also handles radios. Comparing absolute scores across these runs would confound multiple changes.

| Task | First | OCR | MOSS + OCR |
|---|---:|---:|---:|
| click-test | 24 | 24 | 24 |
| click-test-2 | 7 | 18 | 18 |
| click-button-sequence | 7 | 18 | 18 |
| click-color | 7 | 24 | 24 |
| click-button | 10 | 24 | 24 |
| click-option | 0 | 22 | 22 |
| Total out of 144 | 55 | 130 | 130 |

Transcripts differed on at least one step of 47 paired episodes. The sequences of action indices nevertheless agreed on all 144. The two readers each dispatched 185 clicks. OCR had median 83 ms and P95 116 ms per click. MOSS with OCR had median 343 ms and P95 2101 ms. In this small fixed-font setting we saw no success benefit from the language model. The first-region control never submitted a correct radio form. Its poor performance on forms follows in part from the three-click budget and ordering of controls.

Six overlapping layouts produced 12 failures across the two numbered-button tasks. In the other two failures, the instruction and label readings disagreed on short strings and the controller went straight to Submit. In a separate replay after scoring, the evaluator checked the original instruction for seed 207. It requested O0 (letter, digit). Both readers transcribed OO and the label OCR returned 00. The replay used the same HTML and numeric seed in local Chrome and supplied no data to the policies. No real form or account was involved.

## Visibility experiment

Pass `--visible` to both the runner and the scorer and use `--start 200 --count 48` for the runner, then `200 48` as the two positional arguments of the scorer. The original first-region control keeps center clicks. On the other two policies, remove competing bounding boxes from the target and, when its center is covered, find the remaining pixel with maximum distance from the boundary. Reject a fully covered target. The checker verifies that the logged point belongs to just one proposed region.

This diagnostic makes a strong assumption when exactly two rectangles overlap. If only one uppercase label is legible and does not appear in the first clause, it can infer the other target by elimination. That can select an unreadable button and is unsuitable for general computer control. It is confined to this offline benchmark. Radio labels also get a pixel correlation check against the instruction. The policy will not choose Submit as the initial radio action. After a radio click it checks the old location for a colored dot and looks for a unique Submit label. The signal depends on browser styling. All changes are bundled, so paired improvements do not identify each component's contribution.

[Visibility run, 864 episodes](../results/mini-visible.jsonl). All 432 repeated initial RGB digests match the static run. Each split covers the same six tasks and 24 seeds per task.

| Seeds | First | OCR | MOSS + OCR |
|---|---:|---:|---:|
| 200–223, development | 55/144 | 144/144 | 144/144 |
| 224–247, new | 72/144 | 141/144 | 141/144 |

Across all 48 seeds each reader dispatched 381 actions. Median and P95 action times were 82 and 141 ms for OCR, 336 and 980 ms for MOSS plus OCR. The OCR policy used the elimination rule 16 times on development seeds and 12 times on new seeds. A high score here depends on task-specific rules.

Both policies failed the same three new cases. Seed 236 produced just one detected numbered button labeled TWO in both tasks requiring ONE first. The single-box fallback selected it. Seed 238 produced two close radio correlation scores, 1.0000 and 0.9846. The policy abstained. Keep these failures in the results. A general-purpose actuator should refuse a conflicting target even if only one button is visible.
