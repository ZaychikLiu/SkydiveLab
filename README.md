# SkydiveLab

An independent experiment in interruptible computer use. The first release controls a disposable, offline Chromium page. A visual worker proposes **what** to click. Local OCR resolves **where**. A fresh pixel check can veto an old coordinate before dispatch.

[Spoken corrections](REDIRECT.md) continue from an open folder or finished item. A separate browser experiment checks repeated screenshots against the live page.

[Speech interruption](SPEECH.md) compares cancelling at sound detection with waiting for the transcript in 32 paired-policy runs.

[OpenAI's Skydive](https://openai.com/index/meet-skydive/) motivates this work. This project has no affiliation with OpenAI. It does not reproduce a proprietary model, control the host desktop or claim latency parity. There are three separate questions here.

| Question | Test | Observation |
|---|---|---|
| Can we predict a visual token delta? | [Astra differential replay](results/extended.json) | 223/223 saved deltas, including 142 matched controls |
| Can a small visual change disappear? | [TPU tile stress](results/stress.json) | SSIM alone missed 2,048/2,048 clean single-pixel changes of magnitude 24 |
| Can we prevent stale clicks? | [Color](results/beacon.json) and [OCR](results/ocr.json) | Local retry recovered 120/120 scripted relocations |

## Edit a document in an isolated Linux desktop

[Choose fields from a bilingual instruction](desktop/SCOPE.md) with two text planners, then apply the selection to a disposable document. The fresh example-prompt run saved 6/8 requested edits and withheld all eight negative cases.

[Transfer a changing record from xterm to IDLE](desktop/TRANSFER.md). Six late updates produced six correct files with source rechecks and six obsolete files when the check was ignored.

[Run the IDLE editor experiment](desktop/README.md) to replace several visible lines in a disposable document. A fresh Xvfb session hosts the real editor. The final run saved 36/36 correct files and declined 72/72 negative cases, including focus loss and cancellation. The task uses literal replacements in short title-case documents with fixed typography.

## Try a native macOS window or Chrome

[Run the route demo](ROUTES.md) and enter `Find train journeys.` A model can plan multiple labels from the first image. The controller locates each new button on the current screen and checks the heading before clicking. The native helper controls only its own AppKit view. On six Chrome layouts DeepSeek reduced median two-click time from 3.95 to 2.15 seconds. MiniMax made a semantic error that all pixel checks missed.

[Check intent before clicking](SEMANTIC.md) compares local text embeddings and an independent model that only sees the goal and app capabilities. On 72 synthetic Chrome cases, model agreement reduced unwanted clicks from 10 to 1 across 18 unsupported requests and kept all 54 requested paths. The interactive option is opt-in and makes a second API call.

## Change a goal during navigation

[Run the streaming demo](WORKFLOW.md) to interrupt a two-click task, return from the wrong folder and open a different item. DeepSeek and MiniMax followed all 24 expected paths on three generated layouts. Of 18 interventions, 13 cancelled an in-flight response locally. The other five reached a completed response before cancellation. The demo uses real API requests and Chrome with an offline directory fixture.

## Try it on Linux or macOS

The [portable OCR instructions and paired results](LABELS.md) cover a local Tesseract worker, a bundled Chromium option and setup for the interactive client. In a controlled test of the literal command path on Linux, all 24 unique targets were clicked and 120 cases with absent, ambiguous, obscured, similar or replaced labels received no clicks. These pages share one layout generator.

## Try it on macOS with Apple Vision

Use Python 3.10 or 3.11, a recent Google Chrome installation and the Swift command line tools. Playwright launches a new browser process without using a personal profile. Install dependencies in a fresh environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
swiftc -O vision.swift -o vision
python -m unittest -v
python agent.py --show 'click Inbox' 'click Archive' 'click Search' \
  'type cobalt' 'click Find' --expect 'Query cobalt'
```

Press Escape or scroll manually in the page to stop future dispatches. Stopping cannot recall a delivered event. Use only trusted local HTML with `--html`. The browser context has offline networking and blocks service workers. This is a development runner and provides no security boundary for hostile HTML. Only use synthetic data. The controls accept exact visible labels, literal typing and vertical scrolling. An optional `--audio` file uses faster-whisper with an already cached base.en checkpoint. It processes one recorded English command. No microphone is opened.

## Reproduce the experiments

```sh
python bench.py --n 200 --output beacon.json
python bench.py --n 40 --ocr ./vision --output ocr.json
python codec.py
```

Each trial runs four modes in shuffled order. The controller sees PNG pixels only. Fixture JavaScript places six buttons and records the final click. Half the trials deliberately swap the target 24–59 ms after the initial screenshot. A 105 ms artificial wait makes stale coordinates reliably fail. Static controls all passed. Background capture without validation failed every relocation. Validating and repeating the whole wait gave a P95 of 265 ms for color and 338 ms for OCR. Reusing the intent and re-localizing gave 218 and 244 ms. The clock starts at the last layout update. These numbers include the simulated wait and exclude real remote inference. A target can still change between check and click, and identical local pixels can hide a change of account or intent.

The [transport benchmark](results/codec.json) uses 72 synthetic frames. Exact changed tiles use 87,519 bytes versus 115,975 for full packets. Guarded SSIM uses 7,744 bytes but misses 6 of 24 alerts. The live action check uses original pixels. Compression is evaluated separately. Use an authenticated channel for packets. CRC detects corruption only.

### Astra replay

[Yuwei Niu's post](https://x.com/purshow04/status/2133628622401601651) and [the public fixtures](https://github.com/Purshow/astra-video-probe) are the source of the hypothesis. Download the upstream material separately. The compact replay uses the PNG manifest and evaluates 28 hash-matched requests including 20 designated holdouts. The extended replay runs the pinned upstream fixture generators in a temporary directory and applies the independent calculation in probe.py. Review external code first and use an isolated environment. The Python audit hook is a safeguard, not a sandbox.

```sh
git clone https://github.com/Purshow/astra-video-probe ../astra-probe
git -C ../astra-probe checkout 584435a5f0582b1810b93ef6df6ebbdd0eb60ec7
python probe.py ../astra-probe/downloads/astra-reproduce.zip
python extended.py ../astra-probe/downloads/astra-reproduce.zip
python competitors.py ../astra-probe/downloads/astra-reproduce.zip
```

Each prediction uses a measured uncompressed baseline. With Pillow 11.3.0 all 369 reconstructed video request hashes matched the published normalization. Other PNG encoders can differ. Check unmatched_hashes even when mismatches is zero. The replay made no live Astra calls. This does not identify the Skydive encoder.

### A one-pixel shift and the model response

Run `python alignment.py ../astra-probe` for an [offline audit](results/alignment.json) of [Yuwei Niu’s quadrant task](https://github.com/Purshow/astra-video-probe/tree/584435a5f0582b1810b93ef6df6ebbdd0eb60ec7). Each trial adds 36 to a 64×64 square on a gray background of 96. We regenerated the pixels, verified both PNGs against the public manifest and joined the archived responses by request digest and label. There were 48 successful records including one retry. These observations come from the original study.

| Position | Compression | Correct | Input tokens |
|---|---:|---:|---:|
| Aligned | 0 | 11/12 | 695 |
| Aligned | 0.05 | 0/12 | 621 |
| Right and down one pixel | 0 | 12/12 | 695 |
| Right and down one pixel | 0.05 | 12/12 | 629 |

A uniformly changed tile falls just below the threshold. Straddling the boundary changes the variance in neighboring tiles. For the top-left example at position (32, 0), the rule retains zero additional tiles at offset 0 and seven at offset 1. The full 32-offset sweep is a local prediction. A matching periodic failure in a desktop experiment would support shared preprocessing, though scaling, frame timing, cropping and model behavior could all change the effect.

### Model tests

[SmolVLM-256M](results/vlm.json) picked the right label on 1/6 screenshots, or 2/6 with OCR candidates. Use a separate worker environment with torch 2.7.1, transformers 4.56.2 and local safetensors. Run `python vlm.py /path/to/model --bench` with Playwright installed. These are choices only.

The opt-in OpenCode Go adapter requires an authorized API key in OPENCODE_GO_API_KEY. It sends the goal and the screenshot to the provider and may incur charges. Never pass personal content. Tests use only generated fixtures. The optional quick flag requests disabled thinking. Providers may ignore it.

```sh
python provider.py --quick --frames 2 --seed 1219 --n 3
python loop_eval.py --worker 'python provider.py --worker deepseek-v4.1-flash --quick'
```

The [two-frame test](results/pairs.jsonl) checks exact labels in the last image. GLM-5.3 uses a text control. [DeepSeek](results/deepseek-valid.jsonl) and [MiniMax](results/minimax-valid.jsonl) each passed four folder choices, one missing target and one client-side cancellation. The final state is read by the scorer only. Model calls here take snapshots. The controller can cancel during generation, but does not feed new frames into the same decode.

### Accelerator and robotics tracks

New ray tracing and robot simulation work lives in [TPU-RTX](https://github.com/ZaychikLiu/tpu-rtx/tree/main/experiments/visibility). This checkout keeps the earlier fixtures for replay. In the [paired shutter experiment](https://github.com/ZaychikLiu/tpu-rtx/blob/59500802e7aef7f40b8395cc7ae3889657a642e6/experiments/visibility/robot/SHUTTER.md), a hidden target change led to 576 stale commands across 36 two-camera outages. Invalidating a lost estimate suppressed all 576. With a single cover the same rule lost two successful endpoints at 192 pixels.

- [SigLIP](results/siglip.json) on TPU v4 used pre-cropped icons. Forced choice got 24/24 positives and made 24/24 false accepts on absent targets. A calibration threshold reduced false accepts to 0/24 at the cost of six rejected positives. See [ScreenSpot-v2](benchmarks/README.md) for the full screenshot protocol.
- [Cross-attention](moss/README.md) tests frame visibility within a decoder layer. The target behavior is a changed action during one ongoing generation.
- [Meta-World](robot/README.md) uses actual simulator steps. Initial images alone solved the static reach task. This is weak evidence for online control.

MIT covers the original code here. External models, datasets and third-party generators retain their own terms. No weights, upstream fixture archives or private screen captures are distributed.

## Interrupt a pending click

Run `python realtime.py` from an interactive terminal. Type `click Archive`, `click Notes`, `stop`, or `quit`. A new command supersedes the old one. Use `--worker 'python provider.py --worker deepseek-v4.1-flash --quick'` only if you want remote interpretation of the bundled demo. The worker subprocess is restarted on interruption to avoid mixing up responses. An already delivered click cannot be withdrawn, and a provider may still bill for a cancelled request.

[Changing instructions](results/changed.jsonl) tests the case where all buttons stay in place but the heading changes 150 ms into inference. Run `python changing.py --worker 'python provider.py --worker deepseek-v4.1-flash --quick'`. In nine trials, all three changed headings triggered a second request, all three cancellations suppressed execution and all three stable instructions succeeded. This conservative comparison checks the whole PNG and may reject unrelated animations. It demonstrates client-side recovery. It does not show that a model learned about a new image during the same decode.

[The TPU cross-layer check](results/moss-tpu.json) used synthetic weights. Precomputing rotary frequencies in host float64 before converting to float32 reduced maximum XRoPE error from 0.00054948 to 0.00000628 on the tested configurations. The original 0.00003 tolerance is unchanged. The [48-instruction ScreenSpot pilot](results/screenspot48.json) obtained 16 point hits with SigLIP, compared with 3 under a generic prompt. [Meta-World on a Linux TPU host](results/robot-host.json) reproduced the five macOS policy success counts using CPU software rendering.

## Falsifying fixed-coordinate compression

[Wenhao Chai's reply](https://x.com/wenhaocha1/status/2133638322123944185) points to [Gated Residual Tokenization](https://arxiv.org/abs/2509.14199) and [OneVision-Encoder](https://arxiv.org/abs/2602.08683). Inspired by this distinction, `python motion_probe.py` builds two images with the same tile inventory, one shifted and one shuffled. The [offline predictions](results/motion.json) differ. Fixed-coordinate matching predicts zero savings for both, while a vertical search of one tile in either direction with no motion-vector charge predicts 66 versus 6. These are predictions for a future blinded measurement. Neither the existence nor the cost of provider-side motion compensation has been established.

The [archived comparison](results/competitors.json) checks the ordered RGB sequence and the entire regenerated request after removing only the video call compression field. Of 223 deltas, 81 use a different uncompressed pixel sequence. The 142 strict pairs contain 65 distinct ordered sequences, including repeats with different thresholds or prompts. These are retrospective comparisons. The model predicts a usage difference given an observed baseline.

| Rule | Misses in 142 strict pairs | Distinct sequences with a miss | Sum of absolute token errors |
|---|---:|---:|---:|
| Same coordinates | 0 | 0 | 0 |
| Free vertical search | 13 | 11 | 315 |
| Free horizontal search | 6 | 4 | 266 |
| Free search in both axes | 13 | 11 | 497 |
| Always advance two frames | 9 | 9 | 575 |
| Remove corner protection | 131 | 57 | 423 |

Each search includes the center and immediate 32-pixel neighbors along the listed axes, excluding diagonals and wraparound. On trace1 the vertical rule predicts 146 saved tokens and the record shows 128. Motion costs, conditional matching and internal encoders separate from usage accounting remain open questions.

A separate [live two-image control](results/astra-images.json) used the same synthetic pixels as motion_probe.py with two PNG attachments per Codex CLI turn. Each turn ran in an empty work folder except for the same two filenames. All four turns reported 18,204 total input tokens including agent context. The static repeat changed the answer. These images contain random noise within each tile. This tiny control measures neither video compression nor robust visual reasoning.

### What changed after the pilot

The [full ScreenSpot-v2 pass](results/screenspot-full.json) hit **385/1,272 (30.27%)** on a TPU v4 host. The text subset was 309/718 and the icon subset 76/554. A generic prompt hit 47/1,272. The grid contained no point in 275 of the target boxes. The 48-row pilot is included in the full pass and must not be added to its denominator. The [protocol](benchmarks/README.md) describes this frozen retrieval baseline.

For a live pixel change, `changing.py --watch` interrupts the worker instead of waiting for the obsolete answer. It passed [8/9](results/interrupt.jsonl) here. The failure was an unchanged instruction, where the model opened Drafts instead of Notes. Adding `--check-heading` checks an explicit user-specified form of the task against the heading read by OCR. That [repeat](results/heading.jsonl) passed 9/9, but it never exercised the conflict branch. The rejection path has a separate deterministic unit test. Do not infer a reliability gain from a single repeat. The interactive runner supports the same checks with `--watch` and `--prefix PREFIX`. Neither option is enabled by default.

A [pixel-only refinement](results/screenspot-refine.json) of the frozen ScreenSpot points raised accuracy to **529/1,272 (41.59%)**. It gained 162 hits and lost 18. This is exploratory post-processing on the same dataset. The [TPU-RTX projection check](robot/rtx_tpu.json) separately recovered the simulated goal from 8 stereo pairs. It tests rendering and camera geometry, not a learned robot controller.

In a [custom moving-goal experiment](robot/README.md#mid-episode-redirects), checking marker visibility and stereo consistency raised success from 11/50 to 48/50 on matched episodes. A separate seed yielded 49/50 with the checked controller. This uses CPU simulation and fixed cameras.

### Commands cancelled before scheduling and transient screen changes

Run `python races.py --ocr ./vision` on macOS. The offline Chromium fixture cancels a command before its coroutine starts, swaps an underlying record through a loading screen that restores identical pixels during OCR, or leaves the record unchanged. The scorer records actual button clicks with the backing record ID. The controller sees only images. The fixture forces a capture during the transition, so this measures response to an observed change, not the probability of sampling it.

Using the same harness with [ecf00ab](https://github.com/ZaychikLiu/SkydiveLab/tree/ecf00abd030da700050ca9910a9e3b749c8f2e06), [the old runtime](results/races-before.jsonl) dispatched 10/10 cancelled clicks and 10/10 clicks on the replacement record. [The revised runtime](results/races-after.jsonl) dispatched zero in each condition. Both sent all 10 stable clicks. Commands now carry the epoch from submission. A literal click stops on a sampled change and requires a new command. Model-guided instructions may replan. A transition entirely between captures or after the last check can still escape detection.

The [checkpoint test](moss/README.md#device-results) now covers all 12 trained MOSS cross-attention layers independently on TPU v6e with synthetic activations. All passed the fixed-cache replay and future-frame checks. One layer failed the direct float32 PyTorch comparison by a small margin. The [results](results/moss-fixed.json) retain this failure and a float64 diagnostic. A separate [screen experiment](moss/SCREEN.md) tests the complete checkpoint.

[Mid-generation screenshots](moss/SCREEN.md) now run on TPU with all five pretrained shards. On four synthetic screens, restricting direct visual attention to the latest frame raised changed-heading accuracy from 6/12 to 8/12 after a response marker. A short prompt reached 12/12 after a silence marker but missed three of four unchanged cases. These are paired offline branches with browser replay and fixed button coordinates. They do not measure live desktop success.

[Live Chromium control on a TPU host](moss/LIVE.md) changes the screen after the model emits Click. Direct continuation recognized four of four STOP screens but reached only two of eight changed targets. A two-stage policy used continuation to veto clicks and a fresh decision to select a button. Reusing visual features and a cached prompt passed 32/32 additional cases with median reaction 241 ms and P95 2.10 seconds. All tasks share four calibrated button templates. The browser is offline, and the harness triggers the change at a known token boundary.

[Three rapid redraws](moss/BURST.md) expose a repeated STOP failure. Skipping obsolete decode work reduced the median from 532 to 437 ms on one paired 16-case block. A separate four-frame replay tests a second STOP vote and resumption. These experiments stay inside an offline browser.

[Browser-timed changes](moss/TIMED.md) use an independent page timer and verify actual click times. Overlapping inference with screenshot capture took 309 ms median and 2308 ms P95 over 48 paired cases. Explicit compositor frame control was slower. Both completed the same calibrated tasks, including all 12 stops. The long tail remains unresolved.

[Closed-loop robot simulation](robot/README.md#closed-loop-tpu-rendering) now feeds TPU-rendered RGB back into a controller after host MuJoCo steps. On a custom moving-target reach test, continuous stereo and a three-camera fallback both reached 100/100. With one primary feed disabled from step six, the fallback reached 96/96 while fixed stereo failed all 96. The policy relies on known camera calibration and marker colors.

[Five MiniWoB++ tasks](moss/MINI.md) expose a failure outside the calibrated interface. On 80 new episodes MOSS succeeded 44 times and clicking the first detected region succeeded 47 times. Cycling labels to reduce position bias gave 41 successes and increased median action time. The harness includes native browser rewards and matched pixel observations for each policy.

The batch command runner now uses the same strict screenshot revision check as the interactive literal click path. Run `python cli_race.py --ocr ./vision` on macOS to check a stable Archive button and a transient loading page that restores identical pixels for a different backing record. The earlier batch path clicked the replacement record. The revised runner rejected it and still clicked in the stable case. Strict checks can reject unrelated page movement too.

[Reading instructions and rechecking layouts](moss/READ.md) compares full-checkpoint transcription with local OCR on six MiniWoB tasks. Both completed 130/144 episodes, with much lower median click latency for OCR. A separate custom experiment moved the controls on a timer. Ignoring the updated screenshot completed 0/30 moved episodes, while rechecking and replanning completed 30/30. This is client-side cancellation in a controlled browser.

The optional [visibility experiment](moss/READ.md#visibility-experiment) raised both readers to 144/144 on the development seeds and achieved 141/144 on new seeds. This uses benchmark-specific elimination and radio-form logic. It is isolated from the desktop command path.

[Contact manipulation with TPU-RTX](robot/PUSH.md) uses a real MuJoCo simulation of Meta-World push-v3 and three rendered RGB cameras plus measured hand position. In a custom lateral disturbance test, the centered controller completed 43/50 with fresh images and 0/50 with only the first image. Without the disturbance it completed 49/50 and 50/50 respectively. All 600 evaluation trajectories replayed on the original Linux hosts. Rendering was slower than the simulated control interval in that configuration.

[Sensor fault trials](robot/SENSOR.md) compare black frames, delayed observations and replayed images carrying new timestamps. The 128-pixel expiry check admitted 764 stale commands under replay. A cross-event digest check admitted zero in the same test.

[Wall-paced robot control](robot/REALTIME.md) continues physics during TPU rendering. Rejecting pre-resume images reduced stale commands from 494 to zero on 48 simulated tasks at 192 pixels. The gripper still moved up to 56 mm during a 100 ms pause. The experiment compares resolution, external change notifications and command limits.

[Timing the whole observation cycle](robot/CYCLES.md) on a new sample, four 128-pixel environments on four TPU v4 chips finished all 175 complete cycles within 75 ms and solved 42/48 disturbed tasks. At 192 pixels, single and batched execution agreed on every recorded action and image digest. Simulation pauses during rendering.

## TPU ray tracing under occlusion

[4K and 8K perspective ray tests](rays/README.md) compare camera precision, triangle boundaries and intersection thresholds on folded meshes. At 8K, scaling the determinant cutoff reduced missing geometry on one near-plane view from 3,075 pixels to 2. Correcting camera rounding in the combined kernel left 0, 0 and 20 errors across three near-plane views. The low camera-origin control still failed with 6,311 errors. The renderer experiments use isolated copies of the pinned TPU-RTX adapter.
