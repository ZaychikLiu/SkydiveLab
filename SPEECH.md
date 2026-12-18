# Can speech interrupt an unfinished click plan?

The first request asks for piano albums. While the visual planner is still answering, the user says “Stop.” Waiting for the final transcript leaves enough time for two clicks. The client can invalidate the current plan as soon as sound crosses a threshold, then decide whether the next utterance names a new goal.

## Paired AppKit trials

Each planner ran the same eight synthetic English pairs twice. Four second clips request a different route and four should leave the initial screen untouched. Playback of clip two starts 550 ms after entering the first planner call. Policy order alternates by case. No click preceded the second detection in these runs. API timing varies across requests.

| Planner | Withdraw on | Exact passes | Stale clicks | First calls cancelled | Clip to detection, median ms | Detection to withdrawal, median ms |
|---|---|---:|---:|---:|---:|---:|
| [DeepSeek V4.1 Flash](results/speech-deepseek.jsonl) | Transcript | 3/8 | 10 | 3 | 91.42 | 1547.68 |
| DeepSeek V4.1 Flash | Sound | 8/8 | 0 | 8 | 90.88 | 0.02 |
| [MiniMax M3.1 Flash](results/speech-minimax.jsonl) | Transcript | 4/8 | 8 | 3 | 90.99 | 1542.74 |
| MiniMax M3.1 Flash | Sound | 8/8 | 0 | 8 | 92.11 | 0.02 |

The last column times a **local change of command version**. It excludes detection, remote computation and device latency. In 21 of 22 local cancellations the client had yet to receive response headers. Server cancellation and billing are unknown. The transcript policy includes the rest of the utterance, silence and recognition.

[Scoring](speech_score.py) requires the exact native action list, final screen and zero stale clicks. A stale click is an old command whose dispatch began at or after detection and returned sent. The clock samples entry to dispatch, before the pipe write. The helper records buttons, without OS event timestamps. A missing receipt invalidates the trial. The helper checks its image before acting. The client checks the command version again after acquiring the pipe lock and drains a pending reply even if the caller leaves. Already delivered actions cannot be undone.

## Reproduce

Follow the [macOS setup](README.md#try-it-on-macos-with-apple-vision). Install ffmpeg and the Samantha and Daniel voices. Run the scorer offline before trying live inference.

```sh
python speech_score.py results/speech-*.jsonl
python -m pip install faster-whisper==1.2.1 aiohttp==3.13.5
python -c "from huggingface_hub import snapshot_download as get; get('Systran/faster-whisper-base.en', revision='3d3d5dee26484f91867d81cb899cfcf72b96be6c')"
swiftc -O Library.swift -o Library
python speech_samples.py /tmp/library-samples
```

Use a fresh sample directory. Set OPENCODE_GO_API_KEY privately for the following paid calls. Audio stays local. Recognized goals and synthetic screenshots go to OpenCode Go. Use synthetic inputs only. The demo opens no microphone.

```sh
python library_demo.py --route --tokens 512 --headless \
  --speech /tmp/library-samples/correct.wav
for model in deepseek-v4.1-flash minimax-m3.1-flash; do
  python speech_bench.py /tmp/library-samples --native ./Library \
    --ocr ./vision --model "$model" > "/tmp/$model.log" &&
  grep '^{"case"' "/tmp/$model.log" > "/tmp/$model.jsonl" &&
  python speech_score.py "/tmp/$model.jsonl" || exit 1
done
```

Chrome accepted both a paced WAV and a real-time raw pipe in separate smoke tests. Each logged an interruption, two sends and a heading match. Only the AppKit benchmark above checks semantic outcomes. For a pipe use `--speech -` with signed little-endian mono PCM16 at 16 kHz, paced in 20 ms blocks. Include at least 400 ms of trailing silence. WAV input is padded automatically.

## Limits

The detector triggers on two consecutive blocks above RMS 240 in PCM units. A short noise burst can cancel useful work. Quiet speech can be missed. English base.en runs locally on CPU with int8 weights. Only a narrow Find, Show or Open grammar can issue a replacement. This filter cannot reliably interpret negation or distinguish nearby speakers. A newer onset invalidates older recognition. Unfinished segments at EOF are discarded. The tests use two synthetic voices, fixed delays and isolated controls. They do not establish conversational duplex performance, safety in noise or recovery after a completed route.

On this Mac NumPy emitted divide, overflow and invalid warnings in the mel matrix multiply. A separate check of all 24 source clips found finite output features (range approximately −0.907 to 1.360). That check cannot rule out numerical issues on other inputs.
