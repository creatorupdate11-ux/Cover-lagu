import subprocess
from pathlib import Path


def normalize_and_trim(
    input_wav: Path,
    output_wav: Path,
    duration_sec: int = 20,
    target_lufs: int = -14,
) -> Path:
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_wav),
        "-t", str(duration_sec),
        "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11",
        str(output_wav),
    ]
    subprocess.run(cmd, check=True)
    return output_wav

