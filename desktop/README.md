# Can a screen reader safely edit two lines in a real editor?

This experiment runs the stock Python IDLE editor in a private Xvfb session. It creates a temporary notes file, finds a line by OCR, clicks it, selects it with Home and Shift+End, types the replacement and checks the screen again. Ctrl+S is permitted only after all edits read back correctly. A separate evaluator compares the saved file with the complete intended text. The temporary file and profile are discarded on exit.

The [edit loop](edit.py) uses screenshots for content. The [Linux adapter](idle_demo.py) uses the X window class to find the editor, checks the focused top-level window and sends XTEST input. It never asks a text widget for its contents. The controller has no file handle. The evaluator creates the fixture and reads the file after dispatch in the same process. This is a reproducibility experiment, not a security boundary. The runner never targets an existing display. Do not use it for private documents.

## Try a request

Use Linux with Xvfb, xauth, fonts-liberation, Python 3.10, Tk 8.6 and idle-python3.10 installed. Run from this folder in a virtual environment. The tests used Ubuntu Jammy packages extracted into a job-local directory, with PRoot supplying the X server's XKB paths. Ordinary system packages do not require PRoot.

```sh
python -m pip install python-xlib==0.33 pillow==11.3.0 numpy==2.2.6 tesserocr==2.8.0
export TESSDATA_PREFIX="$PWD/tessdata"
mkdir -p "$TESSDATA_PREFIX"
curl -fsSL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata -o tessdata/eng.traineddata
echo '7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2  tessdata/eng.traineddata' | sha256sum -c -
python idle_demo.py --request <<'JSON'
{
  "lines": ["Report Draft", "City Berlin", "Owner Alex", "Status Pending"],
  "replace": [["City Berlin", "City Madrid"], ["Status Pending", "Status Ready"]]
}
JSON
```

Inspect [the recorded request](request.jsonl). The input is a synthetic document of up to ten short title-case lines and one to six literal substitutions. Text and keystrokes appear in the output. Each line must have two to five alphabetic words. The fixed-size editor has no scrolling in this task. The controller has no language planner in this experiment.

## Interruptions and errors

The same cancellation epoch covers the entire batch. Focus and cancellation are checked before each key chord. The test harness can switch focus to the root window or cancel after action seven, cancel after the first staged edit, inject an unrelated key before clicking, or corrupt a character mid-edit. Other cases remove or duplicate the requested source or insert the intended destination in advance. The harness moves the caret to the trailing blank line during setup. No save should occur on any of these cases. An interrupted editor can contain a partial edit in memory. Discarding this particular process is essential. This does not test autosave, OS-wide emergency stop, real speech recognition or a focus change inside a single chord.

The [audit](score.py) checks the requested lines, exact key sequence and successive OCR readings on saves, then independently reconstructs the expected disk contents. It distinguishes early refusals from interruptions that were actually triggered. A click can still target the wrong place between the last capture and dispatch. Only lines detected by OCR are compared. A missed duplicate or an incorrectly recognized character can invalidate the visual decision. The file check comes after saving.

## Development evidence

- [Original caret](caret.jsonl) and [moving to the blank line](blank.jsonl) both saved 0/4 positive cases. OCR saw an extra vertical bar. These early traces predate explicit interruption indices.
- [Blank-line caret filtering](pilot.jsonl) saved 4/4 and refused eight negative cases. It excludes only an isolated bar up to four pixels wide.
- [Different fields](varied.jsonl) saved 9/12. Of 24 negative cases, 22 reached the intended check and two stopped before injection.
- [Single-line OCR at two scales](reread.jsonl) saved 18/24 on 72 trials. [Glyph height](height.jsonl) left this unchanged. Both exercised 45/48 negative checks. The first 36 trials repeat the previous layouts. A repeated case-sensitive error was reading West with a lowercase initial.

The final detector uses a monospaced font assumption. It compares the top of a likely capital with the first letter and the median top of lowercase letters without ascenders. Re-reading a crop can also support a title-case transcription. This is specialized to the input format. Uniformly lowercasing both sides before comparison would allow unintended substitutions.

## Final run

The [108-case trace](final.jsonl) contains 36 correct files and 72 exercised refusals. Each of the eight fault types occurs nine times. The first 72 cases were used in development. The final 36 new combinations contributed 12 correct files and 24 exercised refusals. All use the same field vocabulary and font. In [four additional cases](lower.jsonl), a document containing lowercase west did not receive the requested substitution for uppercase West. These counterexamples vary only by row position.

Median time for a successful edit was 982 ms from entering the edit loop to sending Ctrl+S, excluding editor startup, initial caret positioning and the 160 ms wait before reading the file. Trials used CPU slots on Linux hosts in the TPU fleet. No TPU inference was involved. The logs contain synthetic data only.

```sh
python idle_demo.py --varied --count 108 --seed 637 > /tmp/editor.jsonl
python score.py /tmp/editor.jsonl 637
python idle_demo.py --lower --count 4 > /tmp/editor-lower.jsonl
python score.py /tmp/editor-lower.jsonl
python score.py final.jsonl 637
```
