
"""All user options and tuning constants live here."""

from dataclasses import dataclass
from pathlib import Path

WORK_DIR = Path("work")      # Cached intermediate files, one folder per video
OUTPUT_DIR = Path("output")  # Final results

SAMPLE_RATE = 24_000         # Edge TTS native sample rate

# Utterance building
MAX_PAUSE = 0.7              # A longer silence starts a new line (seconds)
MAX_UTTERANCE = 12.0         # Maximum utterance length (seconds)

# Timing fit
MAX_TTS_SPEEDUP = 1.20       # Ask the voice to speak up to 20% faster
MAX_ATEMPO = 1.15            # FFmpeg compression limit
MIN_ATEMPO = 0.92            # Minimum playback speed adjustment

# TTS settings
TTS_CONCURRENCY = 2         # One request at a time to reduce Edge TTS failures
LLM_BATCH_SIZE = 60          # Lines per translation request


@dataclass
class Config:
    source: str
    model: str = "small"
    translator: str = "whisper"
    language: str | None = None
    voice: str | None = None
    device: str = "auto"
    cookies_from_browser: str | None = None
    fresh: bool = False
