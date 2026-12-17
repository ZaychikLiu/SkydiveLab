# When the browser changes during inference

The [token-triggered benchmark](LIVE.md) updates the browser after a specific generated prefix. That gives the evaluator control over token timing. Here the browser starts an independent JavaScript timer after the first screenshot. It changes the target, issues STOP, or redraws the same page after a nominal 15, 45, 85 or 115 ms. The controller never reads the timer. It sees pixels. Browser timestamps record the actual DOM update and click, so a premature click cannot receive credit by chance. The clock measures DOM mutation, not physical display scanout.

All three modes run the same pretrained model, the same reuse policy and the same 16 tasks with a rotated execution order. The browser is local and offline. The buttons are located by matching four calibrated templates. The updated screenshot may arrive before the model emits a word. We keep every trial regardless of timing.

- **playwright** takes PNG screenshots through Playwright after the initial model pass.
- **cdp** captures PNGs directly with Chromium's Page.captureScreenshot and optimizeForSpeed, also sequentially.
- **overlap** uses the same direct capture on the browser thread while a worker runs the initial model pass. It stops sampling on the first changed frame or after eight additional captures. If no change was found it captures again after the worker returns.

Each candidate is checked against a fresh screenshot before execution. If the RGB digest changed, the controller discards the proposal and evaluates the new image. Up to three proposals are allowed per trial. The controller never checks an expected label. It can still miss a transition between the last screenshot and the click. This fixture schedules one update per case. A late decision after a second change would need a different test.

## Reproduce

Use the [live setup](LIVE.md) from this directory. The default seed is 7307. The fixture command needs no accelerator.

```sh
python timed.py --fixture
python timed.py /tmp/moss > timed.log
grep '^{' timed.log > timed.jsonl
python timed_score.py timed.jsonl
```

The [48 device traces](../results/moss-timed.jsonl) include Chromium capture, RGB hashing, initial inference, each subsequent decision, localization, pre-dispatch verification, mouse dispatch and event collection. Stage durations can overlap. The controller only reads the browser telemetry after dispatch or abstention. No timer values feed the model. All 16 outcomes per mode passed, including eight new targets, four explicit STOPs and four unchanged targets.

| Capture | Total median | Total P95 | Change to click median | Guard median | Dispatch median |
|---|---:|---:|---:|---:|---:|
| Playwright | 404 ms | 2501 ms | 743 ms | 24 ms | 1.38 ms |
| CDP | 351 ms | 2360 ms | 294 ms | 21 ms | 1.38 ms |
| Overlap | 300 ms | 859 ms | 253 ms | 17 ms | 1.36 ms |

Total time runs from initial screenshot request until reading the browser log. Change-to-click uses only correctly clicked changed targets, timed within Chromium. Nearest-rank P95 is the maximum for 16 trials. Several isolated two-second waits dominated this sample. The longest Playwright guard took 2158 ms, while its median was 24 ms. Overlap captured a changed frame in nine of twelve changing cases on requests started while the worker was pending. That does not establish that every such request completed before inference returned. The 859 ms outlier included a 618 ms capture. These measurements cover one shared TPU v4 host and one synthetic UI.

## A faster screenshot microbenchmark did not predict faster control

For a paired follow-up, use Playwright 1.51.0 with the Linux Chromium 134 headless shell. The experimental protocol requires both compositor flags in begin.py. The comparison uses two browser processes on one TPU host, one for each mode. Both use the overlapping capture algorithm and the same loaded model. The experimental browser also requests a compositor frame with its screenshot. The flags and browser process change together, so this measures the whole configuration.

```sh
python begin.py --fixture
python begin.py /tmp/moss > begin.log
grep '^{' begin.log > begin.jsonl
python timed_score.py begin.jsonl --paired
```

The [paired run](../results/moss-begin.jsonl) includes seeds 7307, 1319 and 5037. The first repeats the original layout seed. All 48 rows per mode passed, including 24 target changes and 12 explicit stops. Each policy is still evaluated in one synthetic interface. Browser timer callbacks completed within 0.31 ms of the requested delay on the late side. This tells us when the page changed, independently of how long the next screenshot took.

| Capture | Total median | Total P95 | Initial grab median | Over 1 s | Over 2 s |
|---|---:|---:|---:|---:|---:|
| Overlap | 309 ms | 2308 ms | 38 ms | 4/48 | 4/48 |
| Explicit beginFrame | 1038 ms | 2664 ms | 374 ms | 24/48 | 9/48 |

Overlap finished first in 31/48 pairs. Its four slow cases each contained a capture that took at least 1.9 seconds. One was the initial grab, one was taken after the initial inference and two were final checks. Its median initial inference was 86 ms, with P95 of 89 ms. The roughly two-second stalls remain unexplained. Explicit frame control stays an experimental comparison only. The lower P95 in the earlier 16-case run was not reproduced.
