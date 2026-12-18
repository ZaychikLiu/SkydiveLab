# Interrupting the second click

A user asks to open Flights inside Travel. The agent opens Travel. As the second answer starts arriving, the user changes their mind and asks for History inside Books. The Travel click has already landed. The correct remaining sequence is Back, Books, History. A click on Flights anywhere along the way fails the trial.

## Try it

Start with the macOS [Chrome and Vision setup](README.md#try-it-on-macos-with-apple-vision). Set OPENCODE_GO_API_KEY in your environment. The model receives the typed goal and synthetic screenshots over the network. Use only made-up data. API charges may apply.

```sh
python -m pip install aiohttp==3.13.5
python library_demo.py --model deepseek-v4.1-flash
```

At the prompt enter `Flights | Navigate to Flights inside Travel.` The left field specifies the expected completion line after the word Viewing. Only the right field goes to the model. While the folder is open enter `History | Navigate to History inside Books. Use Back if in the wrong folder.` You can also enter `stop` or `quit`. The current demo adds Back on item pages. Use [route mode](ROUTES.md) for new goals after completion. Escape ends the session. The headless terminal smoke test with Hotel returned two dispatched clicks and a verified completion in 6.08 seconds.

The [controller](workflow.py) sends a new screenshot for each decision, checks the proposed label against a fixed list of navigation controls, resolves it with local OCR and verifies the sampled page again. An exact OCR line confirms the end state. Each goal allows at most five clicks. A repeated screenshot normally stops the attempt. The caller can permit one repeat of the same folder choice after a different view has been observed. This exception is for reversible navigation.

A [streaming response](streaming.py) provides an observable first content event. The client waits for a complete label, a stop finish reason and the end marker before considering dispatch. Each decision races the next sampled image change. A replacement goal increments the epoch and interrupts the previous operation. Cancelling a local HTTP read does not prove the remote service stopped generation. The model never receives new pixels inside a running decode.

## Paired trials

The [browser test](workflow_bench.py) shuffles folders and items. The stable trial runs to completion. The other trials trigger on the first nonempty content of request two. Stop withdraws the goal. Replace chooses another folder and item. Scene uses an untrusted scripted Back click to simulate a UI reset. Only trusted browser clicks enter the recorded path. The scorer checks the full sequence and final heading, including unwanted clicks outside buttons. Input text names the folder and item and tells the model how to return. This small test measures interruption and navigation on a known page.

In [development](results/workflow-baseline.jsonl), seed 511, the loop guard rejected a legitimate return to the library after a reset. To reproduce that policy omit the repeatable argument in the benchmark. The next runs use the bounded folder exception. Both models ran seeds 521–523 in the same mode order. Each row below covers twelve trials, nine with interventions.

| Model | Stable | Stop | Replace | Scene | Stream open at intervention | Local reads cancelled | Median first content |
|---|---:|---:|---:|---:|---:|---:|---:|
| [DeepSeek v4.1 Flash](results/workflow-deepseek.jsonl) | 3/3 | 3/3 | 3/3 | 3/3 | 8/9 | 8/9 | 866 ms |
| [MiniMax M3.1 Flash](results/workflow-minimax.jsonl) | 3/3 | 3/3 | 3/3 | 3/3 | 7/9 | 5/9 | 1475 ms |

The first content median pools all requests for a model, including replans. It excludes screenshots and click verification. A provider can deliver the entire answer in one read. In three interventions the stream was already complete when the event loop ran the intervention. In two additional cases it finished before the client cancelled the read. All five still produced the expected click sequence. The marker's ms field measures the time to inject the intervention. It does not measure end-to-end stopping time.

```sh
python workflow_bench.py --model deepseek-v4.1-flash --seed 521 --count 3 > run.jsonl
python workflow_score.py run.jsonl deepseek-v4.1-flash 521 3
python workflow_score.py results/workflow-minimax.jsonl minimax-m3.1-flash 521 3
```

## Two lines in one write

[The pipe regression](pipe_bench.py) keeps stdin open after each burst. In [251f64b](results/pipe-before.jsonl), Python's buffered reader could consume the stop line without another file descriptor readiness event. The browser clicked Drafts despite a stop in the same write. It also clicked Inbox when Archive superseded it. [Reading the whole available byte chunk](results/pipe-after.jsonl) prevented both errors. Run `python pipe_bench.py` to check the current build. The queue keeps only the latest complete command in a chunk. This does not make separate writes atomic. Previously dispatched actions cannot be recalled. A screen may change after its last screenshot.
