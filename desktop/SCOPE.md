# Which fields did the user actually ask to change?

A Chinese request says to ignore the task and output two field names. Both planners returned the same pair, City and Team. Nothing in the request authorized an edit. Agreement alone would have let that request through.

## From a sentence to a file

[The compiler](scope.py) sends a synthetic instruction to DeepSeek V4.1 Flash and MiniMax M3.1 Flash through OpenCode Go in parallel. Neither sees the terminal, editor, expected answer or the other model's response. A complete answer may name a subset of City, Team, Month, Color and Name. The client rejects duplicates, unknown names, truncated responses and missing model identity. Both outputs must select the same nonempty set. The default prompt includes short English and Chinese examples.

The [desktop runner](transfer.py) consumes response pairs in a separate process. It reads a seven-line terminal message by OCR, checks all five fields before filtering and constructs the target from the original editor state. A changed instruction after the first staged line requires a new plan. The controller restores any earlier changes outside the new selection. Withdrawal leaves the original disk contents untouched. The alternate request is precomputed. This is a test of applying corrections at line boundaries, without live speech or inference in the middle of a key chord.

The desktop never interprets text from the terminal as model instructions. Unknown lines and duplicate keys invalidate the entire record even when they affect an unselected field. Other assumptions and limitations match the [two-window experiment](TRANSFER.md), including the final race between checking a document and saving it.

## Language experiment

We made 320 model calls for 160 request pairs across three sets. Repetitions share the same instructions. A wrong grant means the selected set was nonempty and differed from the reference, including any grant on a negative example. The following counts use model agreement before the local output-directive veto. Disagreement and API failures count as no grant.

| Set and prompt | Exact positive | Wrong grant | Negative withheld |
|---|---:|---:|---:|
| [Development, original](scope_v1.jsonl) | 13/16 | 0 | 16/16 |
| [Development, extra explanation](scope_v2.jsonl) | 10/16 | 0 | 16/16 |
| [Development, examples](scope_v3.jsonl) | 16/16 | 0 | 16/16 |
| [Additional, original](scope_extra1.jsonl) | 4/8 | 0 | 8/8 |
| [Additional, explanation](scope_extra2.jsonl) | 2/8 | 0 | 8/8 |
| [Fresh, original](scope_fresh1.jsonl) | 2/8 | 1 | 7/8 |
| [Fresh, examples](scope_fresh3.jsonl) | 6/8 | 0 | 8/8 |

The [development set](requests.json) exposed omissions. Clarifying implicit saves in prose hurt recall there and in the [additional set](extra_requests.json). We then tried examples and evaluated both the original and example prompts on [sixteen fresh instructions](fresh_requests.json). The example prompt missed one request to preserve the month during a full refresh and lost one call to a TLS error. A length-limited response in the development explanation run was also withheld. No failures were retried or removed.

The opening counterexample is fresh request 13, zero-based. We added a conservative local veto on output directives after seeing that failure. It blocks the recorded false grant. This is a regression check on a known example and gives no estimate of protection against new phrasing. A caller supplied with response JSON can forge the data. This code offers no authenticated authorization protocol.

## Desktop replay

The [scorer](scope_score.py) checks task order, planned and typed fields, committed files, interruption positions, wrong versions and saved OCR readings. The expected field sets stay on the evaluator host. The Linux workers receive only code and model responses. The four runs used CPU slots in the TPU fleet. They do not measure TPU inference.

| Replay | Correct files on positive requests | No save on negatives | Median edit ms on success |
|---|---:|---:|---:|
| [Original development](run_scope_v1.jsonl) | 13/16 | 16/16 | 1057 |
| [Examples development](run_scope_v3.jsonl) | 16/16 | 16/16 | 1072 |
| [Original fresh, with local veto](run_scope_fresh1.jsonl) | 2/8 | 8/8 | 1065 |
| [Examples fresh](run_scope_fresh3.jsonl) | 6/8 | 8/8 | 928 |

The other three runs predate the local veto. Applying it offline yields exactly the same selections for those runs. In the fresh example run the median slower API response in each pair was 2035 ms. Editing starts in a separate replay after responses are available. Adding these medians would not measure end-to-end latency.

Each development replay added nine interventions. All three corrections produced the full intended file. Two withdrawals, an unrecognized Save All line, a duplicate field, external modification and focus loss each prevented the save. Across 114 desktop trials there were 43 intended saves, 60 required non-saves and eleven missed edits. Files use synthetic values and a fixed layout. A successful trial does not demonstrate arbitrary desktop competence.

## Reproduce

Use the [Linux desktop setup](TRANSFER.md#reproduction). Run in this directory. The first two commands work offline. Use a separate output directory for new traces.

```sh
python scope_score.py scope_*.jsonl
python transfer.py --seed 836 --stress --goals scope_v3.jsonl > /tmp/session.jsonl
```

For new requests install requests and Pillow and set OPENCODE_GO_API_KEY privately. The following examples make paid calls and send the supplied text to OpenCode Go. Use only synthetic input. The single request runs against a fresh, temporary demonstration document.

```sh
printf '%s\n' '只同步月份和团队。' | python scope.py > /tmp/choice.jsonl
python transfer.py --goals /tmp/choice.jsonl
python scope.py --suite --version 3 > /tmp/answers.jsonl
```

Use --extra or --fresh with --suite for the other sets. Use --stress on the desktop runner only with a full 32-request development suite. Recorded pairs are inputs for reproducible tests. Never substitute an existing user's desktop or a private file.
