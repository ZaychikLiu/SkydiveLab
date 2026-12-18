# A record changes after three edits. Which version reaches disk?

A terminal displays three field updates. An editor contains five fields and a notes line. At the last possible test injection point, every requested change has been typed but the file has not been saved. The terminal switches to a new record. Two fields now need different values, a third field is newly requested, and the field dropped from the request must be restored.

## What the controller can see

[The runner](transfer.py) opens xterm and Python IDLE side by side on a disposable 1840 × 800 Xvfb display. A separate process prints synthetic text in xterm. The controller reads the source from screenshots and looks for a header, three distinct key-value pairs and a footer. Values come from a small fixed vocabulary. Keys accept ASCII case variation. Values and the editor text remain case-sensitive. The controller gets an equality check for the destination file's device, inode, modification time and content digest. File contents are unavailable through that interface. The runner owns both applications and the disk check in the same trust domain.

[The transfer loop](transfer_plan.py) remembers the first editor reading, constructs the full desired document and computes the required line changes. [The editor](edit.py) uses OCR, XTEST clicks and key chords. After each line the cursor moves to the trailing blank line and the full document is read again. Before the next line or save, the controller checks the cancellation epoch, window identities, focus, file version and source crop. It also checks the editor image immediately before acting.

The first source change triggers one new reading and a fresh plan. The desired document uses the original editor state as its base. The controller compares the current editor against the last staged reading before continuing. A second source change aborts the session. An aborted editor can still contain unsaved text. The test closes that process and deletes its temporary profile. This behavior does not handle autosave.

## Cases per seed

- Stable leaves the terminal unchanged.
- Revise changes the source after the first line. Late changes it after all three lines. Both must save exactly once and match the entire second request.
- Cancel, focus loss and an external file write occur after all three edits. No further keys are permitted. The external writer's contents must survive.
- Duplicate keys and an unknown action must produce no input. Churn changes the source after one staged edit in each attempt. It must stop without saving.
- Cached is a deliberate negative control in the disposable harness. It logs the late change but ignores the comparison. Its intended diagnostic outcome is an obsolete file. These files are counted separately from successful saves.

[The scorer](transfer_score.py) regenerates reference records by seed, reconstructs the expected sequence of edits and every typed character, checks OCR readings and interruption positions, and compares the entire final file including the newline. It requires a single final Ctrl+S on positive outcomes and none on refusals. Failed injections do not count as exercised refusals. The checker does not authenticate screen contents or prove which pixels were visible between samples.

## Development

The [first run](transfer_initial.jsonl) read City as city and saved 0/3 intended files. Only the two malformed records exercised their intended refusals. With [case-insensitive field keys](transfer_case.jsonl), 1/6 files saved. Five were refused because the editor image changed before the first click. A diagnostic build [recorded the changed rectangles](transfer_dev.jsonl). All 16 differences were the same one-pixel-wide, 29-pixel-tall strip at the left edge of the blank line. With a small rectangular caret exception, both layouts saved all six correct documents and exercised all twelve refusals. Both negative controls wrote obsolete files.

The subsequent build restricts the exception to a solid vertical change at x = 6, exactly 1 × 29 pixels below the text. This is specific to the tested font and geometry. A changed character elsewhere still vetoes the action. An external change between the final comparison and delivery of Ctrl+S is still possible. These checks do not provide an atomic save.

## Six additional layouts

The [60 new trials](transfer_new.jsonl) use seeds 781 through 786 on two Linux hosts. The vocabulary and typography remain fixed. Each seed pairs the protected and unprotected late-change cases on the same record. The timer starts inside the transfer loop and ends when the save chord is sent or the controller refuses. It includes the 120 ms harness wait on each terminal update. It excludes startup, positioning and the final disk read.

| Condition | Observed result | Median ms |
|---|---|---:|
| Stable | 6/6 correct files | 1,360 |
| Revise | 6/6 corrected files | 2,364 |
| Late | 6/6 corrected files | 3,080 |
| Cached | 6/6 obsolete files | 1,447 |
| Six refusal conditions | 36/36 exercised, no saves | — |

These are short structured updates in a controlled environment. The runner uses two real applications, synthetic records, a fixed parser and a CPU OCR engine. It uses CPU slots on the TPU fleet. It does not test language model planning, free-form document comprehension, microphone input, or arbitrary user applications.

## Reproduction

Follow the [IDLE environment instructions](README.md#try-a-request) and install xterm with the Liberation Mono font. Run from this directory. On Linux the runner creates its own display and writes only disposable fixtures. The first command includes the intentionally unsafe cached comparison on those fixtures. It accepts no user file or terminal command.

```sh
python transfer.py --seed 781 --count 6 > /tmp/transfer.jsonl
python transfer_score.py /tmp/transfer.jsonl 781 6
python transfer_score.py transfer_new.jsonl 781 6
python transfer_score.py transfer_dev.jsonl 701 2
```

The two earlier debugging files predate the cached comparison and contain nine cases per seed. Use transfer_score.check on individual records for these partial suites.
