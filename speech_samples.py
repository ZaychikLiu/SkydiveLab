"""Generate local synthetic speech samples with macOS say and ffmpeg."""

from pathlib import Path
import argparse
import subprocess
import wave

p = argparse.ArgumentParser()
p.add_argument("folder", type=Path)
root = p.parse_args().folder
root.mkdir(parents=True, exist_ok=False)
for voice in ["Samantha", "Daniel"]:
    for i, word in enumerate(
        [
            "Find piano albums.",
            "Find train journeys.",
            "Find history books.",
            "Find flights.",
            "Stop.",
            "Cancel.",
            "Never mind.",
            "Find poetry.",
            "Stop, do not open flights.",
            "Find hotel rooms.",
            "Find the names of musicians.",
            "Find fictional stories.",
        ]
    ):
        f = root / (voice + str(i))
        subprocess.run(
            ["say", "-v", voice, "-r", "170", "-o", str(f) + ".aiff", word], check=True
        )
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(f) + ".aiff",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "s16le",
                str(f) + ".pcm",
            ],
            check=True,
        )

with wave.open(str(root / "correct.wav"), "wb") as f:
    f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    for i in (0, 1):
        f.writeframes((root / f"Samantha{i}.pcm").read_bytes())
        f.writeframes(bytes(32000))
