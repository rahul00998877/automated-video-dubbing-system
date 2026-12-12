
"""Stage 2: speech to timed text with faster-whisper."""
from dataclasses import asdict
from pathlib import Path

from .config import Config
from .models import Word
from .utils import DubError, load_json, log, save_json


def transcribe(cfg: Config, audio: Path, work: Path) -> list[Word]:
    # Whisper translates directly into English unless an LLM handles translation.
    task = "translate" if cfg.translator == "whisper" else "transcribe"

    # faster-whisper expects None for automatic language detection,
    # not the string "auto".
    language = cfg.language
    if language is None or language.lower() == "auto":
        language = None

    cache = work / f"words_{cfg.model}_{task}_{cfg.language or 'auto'}.json"

    if cache.exists():
        log("Using cached transcript")
        return [Word(**w) for w in load_json(cache)]

    from faster_whisper import WhisperModel

    log(f"Loading Whisper '{cfg.model}' (first run downloads it)")

    model = WhisperModel(
        cfg.model,
        device=cfg.device,
        compute_type="auto"
    )

    segments, info = model.transcribe(
        str(audio),
        task=task,
        language=language,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
    )

    log(f"Detected language: {info.language} ({info.language_probability:.0%})")

    words: list[Word] = []
    next_report = 10

    for segment in segments:
        words.extend(
            Word(w.start, w.end, w.word)
            for w in segment.words or []
        )

        percent = 100 * segment.end / info.duration

        if percent >= next_report:
            log(f"Transcribing... {min(percent, 100):.0f}%")
            next_report += 10

    if not words:
        raise DubError("No speech found in this video")

    save_json(cache, [asdict(w) for w in words])

    return words
