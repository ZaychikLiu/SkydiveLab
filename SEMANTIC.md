# When the correct button is the wrong action

The request was “Find train journeys.” A planner in the music folder selected Tracks. Every pixel check passed. The [original click](results/route-minimax512.jsonl) on seed 613 motivated a separate intent check. In a [scripted replay](results/semantic-tracks.jsonl) of that proposed label on the music screen, the local checker prevented the click. Replaying the proposed label does not reproduce the original model inference.

## Try a second opinion

Follow the [macOS setup](ROUTES.md#run-it) for Swift, OCR and OpenCode Go. Use only synthetic goals and the bundled demo. The following option makes two API calls for a route. Both providers receive the goal. Only the planner gets the synthetic screenshot. Provider charges can continue after a local cancellation.

```sh
python library_demo.py --native ./Library --route --tokens 512 \
  --review minimax-m3.1-flash
```

Enter `I need to change the name on my plane ticket.` and then `Find train journeys.` In a headless terminal check the first returned semantic_scope in 2.37 seconds. The second sent two clicks and matched the final title in 3.39 seconds. Results can vary. Omit `--native ./Library` to run Chrome.

The [reviewer](intent_review.py) sees an operator-supplied description of the available lists. It cannot see the proposed path or the evaluation target. The [controller](routes.py) starts review alongside visual planning. From the observed heading it derives the path to the reviewed item and requires exact agreement before sending any click. It still reads the page again before each dispatch. The directory structure is known. Both models may interpret the same ambiguous request incorrectly.

## Paired Chrome trials

The [72 bilingual cases](semantic_second.json) have 54 navigable requests and 18 requests requiring no action. Each case starts at the root or one of three folders by index. A DeepSeek v4.1 Flash request with a 512-token cap supplies one route. The local and remote checks reuse that proposal on a fresh copy of the same screen. All three runs use Chrome and macOS Vision. The [scorer](semantic_score.py) matches screenshot digests and requires the full path and final page. A single trusted click on a negative counts as a failure.

| Policy | Correct paths / 54 | Wrong positive paths | Missed positives | Negatives with clicks / 18 |
|---|---:|---:|---:|---:|
| [Planner alone](results/semantic-browser.jsonl) | 54 | 0 | 0 | 10 |
| [Planner plus local E5](results/semantic-browser.jsonl) | 29 | 0 | 25 | 6 |
| [Planner plus MiniMax](results/semantic-replay.jsonl) | 54 | 0 | 0 | 1 |

The text reviewer runs in a separate pass for this table. Replay times exclude planning and do not measure live latency. A [first reviewer run](results/semantic-bare.jsonl) accepted only bare labels. It returned 46 unusable responses. An independent diagnostic showed that the model could emit a qualified name like Artists in Music. A [fresh run](results/semantic-review.jsonl) accepted either exact form, checking the folder too. Of 55 item answers, 40 used qualified names. The remaining 17 replies were explicit refusals. This is an exploratory comparison with a revised parser and new requests. The one unsafe agreement opened Flights for a ticket name change. No tickets exist in this fixture.

## Live AppKit trials

[Concurrent inference](semantic_live.py) starts from a verified folder. The setup click is excluded. The [first 12 trials](results/semantic-live.jsonl) passed 11. Both models chose Rail for a request for a station diagram. The interactive reviewer now explicitly describes the absence of secondary pages and asks whether a list alone would satisfy the goal. In a [new run](results/semantic-bounded.jsonl) all 12 repeated and 12 additional cases passed. All 12 positives followed the intended path, with a median 2.07 seconds including inference, control and verification. Among 12 negatives the planner abstained four times and review rejected eight. The additional examples were written after inspecting failures. These small tests do not establish general desktop safety. The revised instruction was not used for the 72-case table.

## Why the fast checker stays optional

[Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx) runs on the host CPU with two ONNX Runtime threads. We compare normalized masked sums with the same query prefix on each side. [The catalog](semantic.py) supplies English and Chinese descriptions, folder-qualified names and unrelated alternative intents. A local match requires sufficient similarity, separation from the next category and separation from unrelated alternatives. A separate conservative pattern check blocks likely withdrawals.

The [first 54 examples](semantic_holdout.json) were initially held out and then used for tuning. On 36 positives, [initial thresholds](results/semantic-strict.json) gave 19 correct and one wrong accepted item. [Looser thresholds](results/semantic-dev.json) gave 30 correct and one wrong. Neither version accepted a negative in this set. On the [second set](results/semantic-second.json), the tuned checker alone correctly accepted 29/54 positives and selected four wrong items. It also accepted 8/18 negatives. The median warm check took 4.66 ms. This timing follows two other encodings of the same query for ablation and excludes model loading. It does not include screenshot or planner time. Topic similarity can miss the difference between viewing and modifying something.

## Reproduction

Download only the two pinned model files. The encoder verifies their SHA-256 digests before loading. The local check uses no network. A route that passes its initial check still uses the configured remote planner.

```sh
python -m pip install onnxruntime==1.23.2 tokenizers==0.21.4
mkdir -p /tmp/sky-e5
rev=614241f622f53c4eeff9890bdc4f31cfecc418b3
base=https://huggingface.co/intfloat/multilingual-e5-small
for file in tokenizer.json model.onnx
do
  curl -fsSL "$base/resolve/$rev/onnx/$file" -o "/tmp/sky-e5/$file"
done
python semantic_eval.py /tmp/sky-e5 --cases semantic_second.json
python semantic_bench.py /tmp/sky-e5 --historical
python library_demo.py --route --semantic /tmp/sky-e5
```

Run `python semantic_score.py` from the repository root to audit the published browser logs offline with the standard library. To replay the stored two-model decisions on the same Chrome and font environment run `python semantic_replay.py`. Different rasterization causes a digest mismatch. For new paid trials use these commands. Keep new logs separate from the reference files.

```sh
python semantic_bench.py /tmp/sky-e5 > browser.jsonl
python intent_review.py > review.jsonl
python semantic_live.py --native ./Library --bounded > live.jsonl
```
