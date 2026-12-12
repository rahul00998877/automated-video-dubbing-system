
"""Stage 6: mix English speech at its original timestamps."""

import wave
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE
from .utils import run_cmd

BYTES_PER_SAMPLE = 2
CHUNK_SIZE = SAMPLE_RATE * 10


def stretch(clip: Path, factor: float, out: Path) -> Path:
    """Adjust clip speed while preserving mono audio."""

    if abs(factor - 1.0) < 0.01:
        return clip

    run_cmd([
        "ffmpeg", "-y",
        "-i", str(clip),
        "-af", f"atempo={factor:.4f}",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        str(out)
    ])

    return out


class Timeline:
    """Mix audio clips at their original timestamps."""

    def __init__(self, path: Path, duration: float):
        self.path = path
        self.total = max(1, int(duration * SAMPLE_RATE))

        self.buffer_path = path.with_suffix(
            path.suffix + ".mix.tmp"
        )

        self.buffer = np.memmap(
            self.buffer_path,
            dtype=np.float32,
            mode="w+",
            shape=(self.total,)
        )

        self.buffer[:] = 0.0

    def add(self, clip: Path, start: float) -> float:
        """Add a clip at its original timestamp, mixing overlaps."""

        with wave.open(str(clip), "rb") as source:
            if source.getnchannels() != 1:
                raise ValueError(f"Expected mono audio: {clip}")

            if source.getsampwidth() != BYTES_PER_SAMPLE:
                raise ValueError(f"Expected 16-bit audio: {clip}")

            if source.getframerate() != SAMPLE_RATE:
                raise ValueError(
                    f"Expected {SAMPLE_RATE} Hz audio: {clip}"
                )

            samples = np.frombuffer(
                source.readframes(source.getnframes()),
                dtype=np.int16
            ).astype(np.float32)

        target = max(0, int(start * SAMPLE_RATE))

        if target >= self.total or len(samples) == 0:
            return 0.0

        available = self.total - target
        samples = samples[:available]

        end = target + len(samples)

        # Add instead of writing sequentially.
        # This preserves the original start time when clips overlap.
        self.buffer[target:end] += samples

        return 0.0

    def close(self) -> None:
        """Write the mixed timeline as a normalized PCM WAV."""

        self.buffer.flush()

        peak = 0.0

        # Find peak without loading the entire timeline into RAM.
        for start in range(0, self.total, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, self.total)
            chunk_peak = float(
                np.max(np.abs(self.buffer[start:end]))
            )

            peak = max(peak, chunk_peak)

        # Reduce gain only when overlapping clips exceed PCM limits.
        gain = min(1.0, 32700.0 / peak) if peak > 0 else 1.0

        self.path.parent.mkdir(parents=True, exist_ok=True)

        with wave.open(str(self.path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(BYTES_PER_SAMPLE)
            output.setframerate(SAMPLE_RATE)

            for start in range(0, self.total, CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, self.total)

                chunk = self.buffer[start:end] * gain

                pcm = np.clip(
                    chunk,
                    -32768,
                    32767
                ).astype(np.int16)

                output.writeframes(pcm.tobytes())

        del self.buffer

        try:
            self.buffer_path.unlink(missing_ok=True)
        except PermissionError:
            pass


def mux(video: Path, audio: Path, out: Path) -> None:
    """Replace original audio without re-encoding video."""

    run_cmd([
        "ffmpeg", "-y",
        "-i", str(video),
        "-i", str(audio),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        str(out)
    ])


def write_srt(
    lines: list[tuple[float, float, str]],
    path: Path
) -> None:
    """Write translated subtitles in SRT format."""

    def stamp(seconds: float) -> str:
        ms = round(seconds * 1000)

        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)

        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    blocks = [
        f"{i}\n{stamp(a)} --> {stamp(b)}\n{text}\n"
        for i, (a, b, text) in enumerate(lines, 1)
    ]

    path.write_text("\n".join(blocks), encoding="utf-8")
