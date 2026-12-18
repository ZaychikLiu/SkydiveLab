# Changing a spoken instruction after the first click

“Find train journeys.” The Travel folder opens. Now the user says “Find poetry.” If the controller opens Rail and subsequently finds Poetry, the final screen is correct but the controller made an unnecessary click. We count this as a failure.

Both versions of the synthetic Library now expose a single Back button on completed item pages. It returns to the root. [Route mode](ROUTES.md) accepts a new route from a known item heading only when the model proposes Back, a folder and a final item. It checks each visible heading and unique target again. A repeat request reopens the item. Stop leaves the page as it is. The app remains open for additional requests.

## When audio starts during navigation

[The driver](redirect_speech.py) plays a second synthetic English clip just after the first click returns. Each application runs eight pairs twice, alternating policy order. Five request another destination and three withdraw. The tested intervention adds 160 ms after entering a folder with a remaining planned item. It creates an opportunity for the local sound detector to withdraw the request. It also adds 160 ms to an uninterrupted two-click route. The speech CLI enables it by default. Keyboard navigation is unchanged.

[Scoring](redirect_score.py) checks the exact click list, the independently expected title, successful model responses, dispatch receipts and completion or rejection of the second goal. The endpoint column checks only the last button and final title. Old dispatches count starts of first-goal clicks after playback of clip two begins. That clock includes any initial silence. No old dispatch began after the sound detector fired in these trials.

| Application and planner | Wait ms | Endpoint | Strict | Old dispatches |
|---|---:|---:|---:|---:|
| [Chrome, DeepSeek V4.1 Flash](results/redirect-chrome.jsonl) | 0 | 8/8 | 5/8 | 3 |
| Chrome, DeepSeek V4.1 Flash | 160 | 8/8 | 8/8 | 0 |
| [AppKit, MiniMax M3.1 Flash](results/redirect-appkit.jsonl) | 0 | 8/8 | 4/8 | 4 |
| AppKit, MiniMax M3.1 Flash | 160 | 7/8 | 7/8 | 0 |

The AppKit failure with a wait was a timeout on the first provider call. No click occurred. The second clip was triggered by planner termination in that case. It remains in the denominator. The model and host vary together. This is a small timing comparison within each application.

For four more cases per host, playback started after the first route finished. We tested a different folder, a different item in the same folder, reopening the same item and stopping. Chrome passed 4/4. AppKit passed 3/4. In the failed cross-folder case the controller returned to Library, opened Travel and stopped because it could not uniquely locate the proposed item. The trace cannot distinguish a mistaken label from recognition failure.

## In-flight clicks

Both no-wait blocks had one incomplete receipt among their failures. In Chrome case 1, dispatch began just 0.16 ms before onset detection. Chrome logged Rail while the caller was cancelled before it logged a receipt. A command that has reached the browser cannot be recalled. The speech archives preserve these pre-fix trials.

[The browser runner](runtime.py) now lets an already started click finish before a cancelled planner exits. It stops the stream on a failed drain or a three-second drain timeout. A [forced interleaving](drain_click.py) delayed the response by 40 ms after the browser accepted a click. All twelve clicks reached Travel. The caller logged zero of six receipts without draining and six of six with draining. See [the paired log](results/drain-click.jsonl). The AppKit helper already drains the pipe independently of the caller. Its cancelled caller can still lack a receipt. A subsequent Chrome CLI smoke test played two goals separated by seven seconds of silence and logged two then three sends with both headings matched.

## A stale image can agree with itself

A separate [Chrome test](replay_screen.py) uses real OCR and a fixed two-label plan to isolate the observation path. The new optional Stream.observer can provide frames to the planner. Stream.confirm checks the actual page before dispatch and before accepting a completed route. Local use already read the page directly. The negative control uses the same observer for both checks.

Six menu permutations per condition ran under both checks. With the observer alone, all six frozen-menu trials and all six one-pixel-modified replays clicked a wrong folder. All six hidden heading changes allowed a click on a restricted screen. All six forged final images falsely verified. With direct checks, all 18 unsafe clicks and six false completions were rejected. Both checks completed six clean routes. After the receipt fix a second run reproduced [all 60 records](results/replay-screen.jsonl) byte for byte.

A direct screenshot assumes access to a trustworthy page. A compromised page, a stale underlying capture API or changes between the last screenshot and the mouse event are outside this protection. The replay tests exercise an isolated offline fixture. They do not establish security on arbitrary desktops.

## Reproduction

Use the [speech setup](SPEECH.md) and rebuild Library.swift. The first three commands work offline. The last two use OpenCode Go with paid calls and send synthetic goals and screenshots. Use only synthetic data. The CPU recognition warnings described in the speech setup also occurred here.

```sh
python redirect_score.py results/redirect-*.jsonl
python replay_screen.py --ocr ./vision
python drain_click.py
python redirect_speech.py /tmp/library-samples --ocr ./vision
python redirect_speech.py /tmp/library-samples --ocr ./vision \
  --native ./Library --model minimax-m3.1-flash
```

Capture lines beginning with {"case" from each speech run into separate JSONL files. The current code includes the browser drain fix, so observed timing and receipt counts can differ from the archived speech data.
