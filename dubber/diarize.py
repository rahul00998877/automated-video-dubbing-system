
"""Identify speakers and assign speaker IDs to Whisper words."""

import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .models import Word
from .utils import DubError, log

MODEL_NAME = "pyannote/speaker-diarization-community-1"


def configure_cpu():
    """Configure PyTorch CPU threading for this machine."""

    torch.set_num_threads(min(6, os.cpu_count() or 6))

    try:
        torch.set_num_interop_threads(2)
    except RuntimeError:
        pass


def assign_speakers(words, turns):
    """Assign the speaker active at each word midpoint."""

    turns = sorted(turns, key=lambda item: item["start"])
    assignments = []
    turn_index = 0

    for word in words:
        midpoint = (word.start + word.end) / 2

        while (
            turn_index < len(turns)
            and turns[turn_index]["end"] <= midpoint
        ):
            turn_index += 1

        speaker = None

        if turn_index < len(turns):
            turn = turns[turn_index]

            if turn["start"] <= midpoint < turn["end"]:
                speaker = turn["speaker"]

        assignments.append(speaker)

    return assignments


def load_speaker_timeline(cache: Path):
    """Load and validate an existing speaker timeline."""

    try:
        turns = json.loads(cache.read_text(encoding="utf-8"))

        if not isinstance(turns, list):
            raise ValueError("Timeline must contain a JSON list.")

        for index, turn in enumerate(turns):
            if not isinstance(turn, dict):
                raise ValueError(f"Invalid turn at index {index}.")

            start = float(turn["start"])
            end = float(turn["end"])
            speaker = turn["speaker"]

            if start < 0 or end <= start:
                raise ValueError(f"Invalid timestamps at index {index}.")

            if not isinstance(speaker, str) or not speaker.strip():
                raise ValueError(f"Invalid speaker ID at index {index}.")

        return turns

    except Exception as err:
        raise DubError(
            f"Could not read valid speaker timeline: {err}"
        ) from err


def run_cpu_diarization(audio: Path, cache: Path):
    """Run Pyannote locally when no GPU-generated timeline exists."""

    token = os.environ.get("HF_TOKEN")

    if not token:
        raise DubError(
            "HF_TOKEN is missing. Set your Hugging Face token first."
        )

    try:
        configure_cpu()

        from pyannote.audio import Pipeline

        log("Loading speaker diarization model")

        pipeline = Pipeline.from_pretrained(
            MODEL_NAME,
            token=token
        )

        if pipeline is None:
            raise RuntimeError("Could not load Pyannote model.")

        pipeline.to(torch.device("cpu"))

        # Faster CPU processing, with a possible accuracy trade-off.
        pipeline._segmentation.step = 2.0

        log("Loading audio")

        audio_data, sample_rate = sf.read(
            str(audio),
            dtype="float32",
            always_2d=True
        )

        waveform = torch.from_numpy(
            np.ascontiguousarray(audio_data.T)
        )

        del audio_data

        log(
            f"Identifying speakers using "
            f"{torch.get_num_threads()} CPU threads"
        )

        with torch.inference_mode():
            output = pipeline({
                "waveform": waveform,
                "sample_rate": sample_rate
            })

        annotation = (
            output.exclusive_speaker_diarization
            if output.exclusive_speaker_diarization is not None
            else output.speaker_diarization
        )

        turns = [
            {
                "start": float(turn.start),
                "end": float(turn.end),
                "speaker": str(speaker)
            }
            for turn, speaker in annotation
        ]

        if not turns:
            raise RuntimeError("Pyannote returned no speaker turns.")

        # Save only after successful diarization.
        temporary_cache = cache.with_suffix(".tmp")

        temporary_cache.write_text(
            json.dumps(turns, indent=2),
            encoding="utf-8"
        )

        temporary_cache.replace(cache)

        del waveform, output, pipeline

        return turns

    except Exception as err:
        raise DubError(
            f"Speaker diarization failed: {err}"
        ) from err


def identify_speakers(
    audio: Path,
    words: list[Word],
    work: Path
) -> list[str | None]:
    """Return one speaker ID for each Whisper word."""

    cache = work / "speaker_timeline.json"

    if cache.exists():
        log("Using existing speaker timeline (GPU or cached)")
        turns = load_speaker_timeline(cache)

    else:
        log("No speaker timeline found. Starting CPU diarization.")
        turns = run_cpu_diarization(audio, cache)

    assignments = assign_speakers(words, turns)

    detected = sorted(
        set(
            speaker
            for speaker in assignments
            if speaker is not None
        )
    )

    assigned_count = sum(
        speaker is not None
        for speaker in assignments
    )

    log(f"Detected {len(detected)} speakers: {detected}")

    log(
        f"Assigned speakers to "
        f"{assigned_count}/{len(words)} words"
    )

    return assignments
