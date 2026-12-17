# Literal clicks with an external target

The caller supplies a label such as `click Report`. The worker receives only a screenshot. The controller requires one exact case-insensitive OCR line and rechecks the entire sampled page before dispatch. This exercises the same literal command path as the interactive client. There is no model, task-specific instruction strip or known button position.

## Portable OCR

Use Python 3.10 or 3.11 and a fresh virtual environment on macOS or Linux. From the repository root run the following with the virtual environment activated. The executable worker uses the Python interpreter on PATH.

```sh
python -m pip install -r requirements.txt scipy==1.15.3 tesserocr==2.8.0
python -m playwright install chromium
mkdir -p tessdata
curl -fsSL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata \
  -o tessdata/eng.traineddata
python -c 'from pathlib import Path
import hashlib
digest = hashlib.sha256(Path("tessdata/eng.traineddata").read_bytes()).hexdigest()
assert digest == "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"'
python agent.py --channel chromium --ocr ./text_worker.py \
  'click Inbox' 'click Archive' 'click Search' 'type cobalt' 'click Find' \
  --expect 'Query cobalt'
```

Use `--channel chrome` with a local installation of Google Chrome. Run `python realtime.py --channel chromium --ocr ./text_worker.py` for an interactive window on a host with a display. The English [Tesseract data](https://github.com/tesseract-ocr/tessdata_fast) can also reside in a directory specified by TESSDATA_PREFIX. The Linux benchmark ran on a TPU host in CPU mode, using Python 3.10 and Playwright 1.51.0 with its Chromium 134 headless shell. The macOS run used Chrome 159. Browser fonts, device scale and font rendering affect the result.

The worker estimates text polarity from a local background blur. It removes large sparse connected components such as borders before reading enlarged text lines. Increasing the blur radius from 11 to 22 pixels and removing borders together recovered large bold words in the development layouts. These heuristics can also remove relevant visual features. The page stays offline. Use trusted self-contained test pages only.

## Browser test

```sh
python label_bench.py --channel chromium --start 413 --count 24 > labels.jsonl
python label_score.py labels.jsonl 413 24
```

Change the OCR argument to `--ocr ./vision` for Apple's Vision worker and use `--channel chrome` for the macOS comparison. The fixture varies position, colors, font family, weight, size and labels from a small English vocabulary. It uses the same four-cell layout family throughout. One positive case per seed has a unique requested label. The five negatives are an unrelated lone button, duplicate targets, a fully opaque cover, a singular/plural neighbor, and replacement after the screenshot but before OCR. The latter has the same first image as the positive case. The evaluator records trusted click events, including misses outside controls. An abstention on a positive is a failure.

| Environment | Seeds | Correct positive clicks | Unwanted clicks on negatives |
|---|---|---:|---:|
| [Portable prototype](results/labels-before.jsonl), macOS | 401–412 | 0/12 | 0/60 |
| [Portable revised](results/labels-portable.jsonl), macOS | 401–412 | 12/12 | 0/60 |
| Portable revised, macOS | 413–436 | 24/24 | 0/120 |
| [Vision](results/labels-vision.jsonl), macOS | 413–436 | 24/24 | 0/120 |
| [Portable revised](results/labels-linux.jsonl), Linux | 413–436 | 24/24 | 0/120 |

Positive command medians on the last three rows were 126.5, 91 and 210 ms. The clock includes captures, OCR and click dispatch. It excludes page creation and worker warm-up. The Linux and macOS runs use different hosts and fonts. A zero failure count here gives no guarantee about arbitrary pages. In particular two identical buttons can still appear unique if OCR misses one. A page can also change after the last screenshot.

## Conflicting evidence on MiniWoB++

The [earlier diagnostic](moss/READ.md) sometimes clicked a lone button labeled TWO when the instruction requested ONE. It also allowed a partial string match in the image to override an exact OCR result. Current named clicks require an exact unique label for the current clause. A partially hidden crop can be read again with the overlapping region masked. The old rule for inferring a hidden button by elimination is removed. For radios, prefer a unique full text match. A fallback must have agreement between visual correlation and text similarity. The optional `--bounded` variant limits correlation to an estimate of the second printed word and changes the similarity thresholds. This is an exploratory rule for these English forms only.

Use the [pinned upstream checkout](moss/MINI.md) and the same OCR data as above. Reproduce the baseline with [13c62c0](https://github.com/ZaychikLiu/SkydiveLab/tree/13c62c0cada31dbf87377e501e656dfa9f346123) and a count of 36. Both current runs use a count of 60. Use `--bounded` only on the second current run.

```sh
python moss/read.py upstream/miniwob/html/miniwob tessdata \
  --channel chrome --start 224 --count 60 --visible > strict.jsonl
python moss/strict_score.py results
```

The scorer checks the three published logs, including per-seed RGB digest, boxes, browser, control actions, bounds and native rewards. The paired comparison uses local Chrome for all variants. This is separate from the earlier TPU transcription results. An unfinished episode always counts as a failure. The native reward cannot by itself identify every unwanted click. For example, the old sequence run on seed 236 clicked once without terminating.

| OCR policy | Seeds | Success | Terminal negative | Unfinished | Unfinished after a click |
|---|---|---:|---:|---:|---:|
| [Earlier rules](results/mini-prior.jsonl) | 224–259 | 211/216 | 2 | 3 | 1 |
| [Strict](results/mini-strict.jsonl) | 224–259 | 189/216 | 0 | 27 | 0 |
| [Bounded comparison](results/mini-bounded.jsonl) | 224–259 | 197/216 | 0 | 19 | 0 |
| Strict | 260–283 | 126/144 | 0 | 18 | 0 |
| Bounded comparison | 260–283 | 133/144 | 0 | 11 | 0 |

The first 36 seeds include the failures used to design the checks. Seeds 260–283 were new to the strict run and reused after observing its aggregate score. No earlier-rule baseline was run on that split. The optional comparison recovered 15 completions across the two splits. The strict variants refused both conflicting first clicks at seed 236. The earlier radio error at seed 253 illustrates why exact text has priority. The controller transcribed the target correctly, but a different short label scored higher against the entire instruction. The updated variants selected the exact label. The six tasks and their controls are highly correlated, and a stricter rule can reject valid duplicate choices.
