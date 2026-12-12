
"""Select an English TTS voice.

Voice selection is configurable because pitch alone cannot reliably
identify a speaker's gender.
"""

import os
import wave
from pathlib import Path

import numpy as np

from .models import Segment

MALE_VOICE = "en-US-AndrewMultilingualNeural"
FEMALE_VOICE = "en-US-AvaMultilingualNeural"

# Male is the default. Override with DUBBER_VOICE when needed.
DEFAULT_VOICE = MALE_VOICE

SUPPORTED_VOICES = {
    "male": MALE_VOICE,
    "female": FEMALE_VOICE,
}


def estimate_pitch(samples: np.ndarray, rate: int) -> float | None:
    """Estimate median fundamental frequency for diagnostics only."""

    size = int(0.04 * rate)
    low = max(1, int(rate / 350))
    high = min(size, int(rate / 70))

    pitches = []

    for start in range(0, len(samples) - size, size):
        frame = samples[start:start + size].astype(np.float64)
        frame -= frame.mean()

        if np.sqrt(np.mean(frame ** 2)) < 300:
            continue

        corr = np.correlate(frame, frame, mode="full")[size - 1:]

        if corr[0] <= 0:
            continue

        lag = low + int(np.argmax(corr[low:high]))

        if corr[lag] > 0.4 * corr[0]:
            pitches.append(rate / lag)

    return float(np.median(pitches)) if pitches else None


def choose_voice(
    audio: Path,
    segments: list[Segment]
) -> tuple[str, float | None]:
    """Choose a configured voice; pitch is diagnostic, not gender detection."""

    selected = os.getenv("DUBBER_VOICE", DEFAULT_VOICE).strip().lower()

    if selected not in SUPPORTED_VOICES:
        raise ValueError(
            f"Invalid DUBBER_VOICE: {selected!r}. "
            "Use 'male' or 'female'."
        )

    voice = SUPPORTED_VOICES[selected]

    chunks = []
    total = 0.0
    pitch = None

    with wave.open(str(audio), "rb") as wav:
        rate = wav.getframerate()
        frame_count = wav.getnframes()

        for segment in segments:
            if total >= 60:
                break

            start = min(
                max(int(segment.start * rate), 0),
                frame_count
            )
            count = min(
                max(int(segment.duration * rate), 0),
                frame_count - start
            )

            if count <= 0:
                continue

            wav.setpos(start)
            chunks.append(
                np.frombuffer(
                    wav.readframes(count),
                    dtype=np.int16
                )
            )

            total += count / rate

    if chunks:
        pitch = estimate_pitch(np.concatenate(chunks), rate)

    return voice, pitch
