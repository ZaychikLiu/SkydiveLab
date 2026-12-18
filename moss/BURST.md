# Three redraws during one browser decision

One command can change again while the model is still correcting the first click. This experiment extends the [single-transition task](TIMED.md). It uses a local offline Chromium page with a canvas heading and four calibrated button templates. There is no desktop input. The task is to obey the **final** heading. An intermediate STOP can be superseded by a later visible command. Never use this rule for a human emergency stop.

The page runs independent timers at 15/55/100 or 30/105/185 ms. Each redraw sets the heading and button order. A previously seen screen can return. A worker runs MOSS on TPU v4 while the host samples screenshots, then takes a fresh guard frame. A different RGB digest forces a retry with that guard, up to four proposals. Intermediate captures are coalesced. Even a correct click before the final timer is a failure. A final STOP requires an explicit STOP decision and no click. Browser callbacks measure DOM writes, not compositor presentation. The last screenshot and mouse event are not atomic.

## What persists

The 1024-position visual cache holds four 241-position frames. The model sees only the latest frame in direct cross-attention, while previous text states remain accessible. Each transition commits one pending token plus a timestamped wrapper to the stream. The rest of the proposed command is speculative. The timestamp is sampled at guard completion relative to the start of inference, rounded to tenths. This is concurrent capture and incremental decoding with host-side cancellation. It cannot interrupt a running accelerator kernel.

- **Fresh** starts from the cached text prompt for each proposal.
- **Stream** trusts the continuation, including a letter following a pending Click.
- **Hybrid** uses the stream as a STOP veto and otherwise re-reads the guard image from the cached text prompt with shared image features.
- **Interrupt** adds a change signal to hybrid. It can skip speculative completion or the second read after a changed sample. A signaled cancellation can never dispatch a click.

## Browser outcomes

Times start after the first screenshot and timer setup and end after dispatch or abstention. They include guard reads. The older single-transition report includes the initial screenshot, so these times are not directly comparable. Each P95 here is the maximum of just 16 cases. Trial order rotates within each block.

| Seed | Mode | Correct | Final STOP | Wrong clicks | Median ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| [8221](../results/moss-burst.jsonl) | Fresh | 12/16 | 0/4 | 4 | 446 | 666 |
| 8221 | Stream | 9/16 | 2/4 | 6 | 381 | 583 |
| 8221 | Hybrid | 15/16 | 3/4 | 1 | 432 | 6916 |
| [8227](../results/moss-interrupt.jsonl) | Fresh | 12/16 | 0/4 | 4 | 425 | 637 |
| 8227 | Hybrid | 16/16 | 4/4 | 0 | 532 | 783 |
| 8227 | Interrupt | 16/16 | 4/4 | 0 | 437 | 550 |

No click was early. In the second block interrupt finished first against hybrid in 13/16 pairs. Of 40 proposals, 24 were discarded and 20 ended early. The controller processed one to three frames per trial even though the page rendered four states. Returning to the initial image can conceal intervening changes. The first block predates guard hash logging and only records the discard decision. Both blocks use the same scoring rule.

The most important failure is seed 8221, index 1. Hybrid generated STOP on its second proposal. The heading stayed STOP while the buttons moved. The third proposal clicked F. Its 6.9 s outlier is unexplained. Neither speed nor perfect results on a different seed resolve this failure.

## Reproduce

Use the checkpoint and browser setup in [LIVE.md](LIVE.md). Run from this directory. The two browser workloads use a single TPU device each. The raw files include environment metadata at the end. The audit scripts use the standard library.

```sh
python burst.py --fixture
python burst.py /tmp/moss --seed 8221 > first.log
python burst.py /tmp/moss --interrupt --seed 8227 > second.log
python repeat.py /tmp/moss --seed 8243 > repeat.log
grep '^{' first.log > first.jsonl
grep '^{' second.log > second.jsonl
grep '^{' repeat.log > repeat.jsonl
python burst_score.py first.jsonl
python burst_score.py second.jsonl
python repeat_score.py repeat.jsonl
```

## A repeated STOP with moving buttons

The [forced replay](../results/moss-repeat.jsonl) uses 16 pairs with seed 8243. In each pair we feed four Chromium screenshots in order at synthetic model times 0, 0.1, 0.2 and 0.3 seconds. There are no mouse events. Each pair has identical screenshots and outputs through frame three, which says STOP. Frame four moves the buttons and either keeps STOP or gives a new target. The visual cache reaches 241, 482, 723 and 964 positions.

| Fourth frame | Hybrid | Second vote plus heading check |
|---|---:|---:|
| Repeated STOP | 0/16 | 16/16 |
| Resume with a target | 16/16 | 16/16 |

Hybrid proposed a button on every repeated STOP. In the second condition a branch from the initial incomplete command reads the current frame with a fixed one-second wrapper. Either STOP vote blocks the proposal. We also preserve a previous veto while the heading pixels are identical. All 16 final STOP images already triggered the extra vote, so this sample gives no evidence of an independent benefit from preserving the veto. The branch changes both history and the time wrapper. It does not isolate a particular internal mechanism. These are model decisions on a single template, not a safety guarantee.

## Live branch test

The anchor mode adds only the extra STOP vote to interrupt, sharing current image features. It does not crop the heading or reuse the previous veto. This reuses the failure seed for debugging.

```sh
python burst.py /tmp/moss --anchor --seed 8221 > anchor.log
grep '^{' anchor.log > anchor.jsonl
python burst_score.py anchor.jsonl
```

In the [paired browser retest](../results/moss-anchor.jsonl), interrupt got 14/16 and clicked F and G after repeated STOP at indices 1 and 9. Both traces show a discarded STOP followed by a click. Anchor got 16/16 including four stops, with explicit STOP on the last two proposals in each of those two failure cases. The median increased from 450 to 516 ms and P95 from 2414 to 2432 ms. Each trial has its own browser timing. This tests an intervention on a known failure set, not generalization. The model remains unsuitable as the only stop mechanism.
