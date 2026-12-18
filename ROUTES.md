# Can a controller reuse a plan after the first click?

Type `Find train journeys.` The directory opens in a browser or in a small native macOS application. The model sees a screenshot and a vocabulary of three folders, nine items and Back. The prompt does not give it the folder-to-item mapping, answer label, coordinates or expected final page. In route mode it can propose `Travel > Rail`. The client still reads the heading and finds the next button on every screen.

## Run it

Use the [macOS setup](README.md#try-it-on-macos-with-apple-vision), including the Vision executable. Set OPENCODE_GO_API_KEY in the environment. This opt-in client transmits the goal and synthetic app images to OpenCode Go and may incur charges. Keep input synthetic. Use Python 3.10 or 3.11.

```sh
python -m pip install aiohttp==3.13.5
swiftc -O Library.swift -o Library
python library_demo.py --route --native ./Library
```

At the terminal enter `I want to travel by train.` Use `stop` to withdraw an unfinished goal and `quit` to exit. Another line replaces the goal. The item screen now has Back. A new route may return to Library and open another item in the same session. See [spoken corrections](REDIRECT.md). Omit `--native ./Library` for Chrome. The visible native smoke test opened Travel and Rail with one request in 2.48 seconds. A separate Chrome smoke test took 3.08 seconds. Each is a single observation.

The [AppKit fixture](Library.swift) makes a two-column grid with native buttons. It renders its own content view to a PNG. [Python](native.py) converts screenshot coordinates to normalized coordinates. The helper hit-tests the point and calls performClick on the button there. This does not inject system-wide mouse events and cannot control arbitrary applications. External occlusion is invisible in a view capture. Chrome uses a different layout and records trusted DOM clicks. Both fixtures share the same directory and the same upper heading band. An early native capture had transparent background and produced empty OCR. Drawing an opaque white background restored text recognition.

## Paired experiment

[The controller](routes.py) accepts up to three labels per goal. Step asks for one label per screenshot. Plan asks for the full sequence. Both require the expected heading, one exact OCR match, the current command epoch and a fresh image comparison before dispatch. A mismatch stops the route. One request still sees one image. Stop and replace are injected immediately after dispatch of the first click. Wrong changes the heading to Restricted at the same boundary while leaving the buttons visible. This differs from [interrupting a streaming answer](WORKFLOW.md).

[The evaluator](route_score.py) reconstructs the target from the seed. It requires the exact action sequence and final title. A failed first click cannot count as a successful stop. The internal event named verified checks the title against the model's own choice. The interactive route client calls this view_matched. A correct title alone never establishes that the requested task succeeded.

[Development](results/route-dev.jsonl) used seed 610. Chrome used seeds 611–616 with six trials of each mode per policy. AppKit used 611–613 with three per mode per policy. Step and plan swap order across seeds and modes. The terminal clock starts before the first screenshot and includes OCR, model calls, user intervention and final view validation. Initialization and scoring are excluded. The table uses the median difference between matching successful trials, expressed as time saved by planning. Failed attempts remain in the success counts. The request cap is in tokens per call.

| Surface, model and cap | Step correct | Plan correct | Stable saved (pairs) | Replacement saved (pairs) |
|---|---:|---:|---:|---:|
| [Chrome, DeepSeek v4.1 Flash, 128](results/route-deepseek.jsonl) | 24/24 | 24/24 | 1.74 s (6) | 3.38 s (6) |
| [AppKit, DeepSeek v4.1 Flash, 128](results/route-appkit.jsonl) | 12/12 | 12/12 | 2.08 s (3) | 3.22 s (3) |
| [Chrome, MiniMax M3.1 Flash, 128](results/route-minimax.jsonl) | 22/24 | 19/24 | 1.72 s (5) | 2.31 s (2) |
| [Chrome, MiniMax M3.1 Flash, 512](results/route-minimax512.jsonl) | 23/24 | 22/24 | 0.93 s (4) | 2.43 s (5) |

DeepSeek on Chrome took a median 3.95 seconds per stable step-by-step task and 2.15 seconds with a plan. Replacement took 7.86 and 4.20 seconds. The differences of these medians need not equal the median paired differences above. Each successful stable plan used one request instead of two. A successful replacement used two instead of four. Stop and wrong each used one. Across all four modes DeepSeek used 48 calls for step and 30 for plan. The test has repeated goals and a small vocabulary. Hosts, network load and concurrent runs varied.

## Failure analysis

MiniMax at 128 had six parser failures without first content and one late response that expired before dispatch. In a [separate first-screen probe](results/route-cap.jsonl), two of six requests at 128 hit the output limit with no content and all six at 512 finished normally. The original six parser failures lacked finish details. Attribution to truncation for all six is unproven. Run `python route_cap.py` to repeat the schedule. The probe recorded length errors as ValueError. The revised decoder calls these OutputLimit and rejects incomplete answers.

At 512 the two plan failures were a connection failure and a missing or ambiguous match. On seed 613, replacement asked for train journeys from the music screen. Step chose Tracks and reached Viewing Tracks. That click passed every screen check. The required path went through Back, Travel and Rail. Plan got this case right. The experiment shows why a controller needs separate outcome evidence. Increasing a cap cannot solve semantic ambiguity.

The original AppKit trials ran offscreen before adding the visible window and a final in-process digest check. Timing excludes this additional check. The [post-change race test](results/native-race.jsonl) changes the heading after Python's final screenshot. A fresh SHA-256 comparison inside the AppKit helper blocked the click, while the unchanged control clicked Travel. It covers one controlled race. It cannot distinguish two records with identical pixels.

## Reproduce and inspect

```sh
python route_bench.py --seed 611 --count 6 > chrome.jsonl
python route_score.py chrome.jsonl deepseek-v4.1-flash 611 6
python route_bench.py --native ./Library --seed 611 --count 3 > appkit.jsonl
python route_score.py appkit.jsonl deepseek-v4.1-flash 611 3
python native_race.py --native ./Library
python route_bench.py --model minimax-m3.1-flash --tokens 512 \
  --seed 611 --count 6 > mini.jsonl
python route_score.py mini.jsonl minimax-m3.1-flash 611 6
```

Use `--tokens 128` for the first MiniMax series. The first Chrome logs predate the explicit surface and tokens fields. The scorer defaults those records to Chrome and 128. The cap retest reused layouts and ran later. These measurements do not isolate server load or show parity with a continuous-video model.
