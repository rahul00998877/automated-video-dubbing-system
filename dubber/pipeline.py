
"""Runs the dubbing stages and records processing times."""

import asyncio
import hashlib
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

from . import (
    diarize,
    download,
    mix,
    segment,
    synthesize,
    timing,
    transcribe,
    translate,
    voice,
)
from .config import OUTPUT_DIR, WORK_DIR, Config
from .models import Segment
from .utils import log, media_duration, save_json


@contextmanager
def stage(name: str, times: dict):
    log(f"=== {name} ===")
    started = time.time()
    yield
    times[name] = round(time.time() - started, 1)
    log(f"{name} done in {times[name]}s")


def run(cfg: Config) -> Path:
    job = hashlib.sha1(cfg.source.encode()).hexdigest()[:10]
    work = WORK_DIR / job

    if cfg.fresh:
        shutil.rmtree(work, ignore_errors=True)

    clips = work / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    times: dict[str, float] = {}
    started = time.time()

    with stage("Download", times):
        video = download.fetch_video(cfg, work)
        audio = download.extract_audio(video, work)
        duration = media_duration(video)

    with stage("Transcribe", times):
        words = transcribe.transcribe(cfg, audio, work)
        log(f"{len(words)} words transcribed")

    with stage("Speaker Detection", times):
        speaker_ids = diarize.identify_speakers(audio, words, work)

    with stage("Build Segments", times):
        lines = segment.build_segments(words, speaker_ids)
        log(f"{len(lines)} sentence segments created")

    speaker_groups = sorted(
        {line.speaker for line in lines if line.speaker is not None}
    )

    log(f"Speakers in video: {len(speaker_groups)}")

    with stage("Translate", times):
        translate.translate(cfg, lines, work)

    # Confirmed speaker-to-voice mapping:
    # SPEAKER_00 and SPEAKER_01 = Dr. Sweta (female)
    # SPEAKER_02 = Raj Shamani (male)

    if cfg.voice:
        default_voice = cfg.voice
        voice_map = {
            speaker: cfg.voice for speaker in speaker_groups
        }
        log(f"Using configured voice for all speakers: {cfg.voice}")

    else:
        default_voice = voice.MALE_VOICE

        voice_map = {
            "SPEAKER_00": voice.FEMALE_VOICE,
            "SPEAKER_01": voice.FEMALE_VOICE,
            "SPEAKER_02": voice.MALE_VOICE,
        }

        log("Using confirmed speaker-to-voice mapping:")

        for speaker in speaker_groups:
            selected_voice = voice_map.get(
                speaker,
                default_voice
            )
            log(f"{speaker}: {selected_voice}")

    with stage("Synthesize", times):
        spoken = asyncio.run(
            _synthesize_all(
                lines,
                voice_map,
                default_voice,
                clips,
                duration
            )
        )

    output = OUTPUT_DIR / f"{job}_english.mp4"

    with stage("Mix", times):
        stats = _assemble(lines, spoken, work, duration)

        mix.mux(video, work / "dub.wav", output)

        mix.write_srt(
            [(s.start, s.end, s.english) for s in lines],
            OUTPUT_DIR / f"{job}_english.srt"
        )

    report = {
        "source": cfg.source,
        "video_minutes": round(duration / 60, 1),
        "processing_minutes": round(
            (time.time() - started) / 60, 1
        ),
        "stage_seconds": times,
        "model": cfg.model,
        "translator": cfg.translator,
        "voice": default_voice,
        "speaker_voices": voice_map,
        "speakers_detected": speaker_groups,
        "timing": stats,
    }

    save_json(OUTPUT_DIR / f"{job}_report.json", report)

    log(f"Finished: {output} (took {report['processing_minutes']} min)")
    log(f"Timing: {stats}")

    return output


async def _synthesize_all(
    lines: list[Segment],
    voice_map: dict[str, str],
    default_voice: str,
    clips: Path,
    duration: float,
) -> list[Path | None]:

    limit = synthesize.new_limit()
    done = 0

    async def one(index: int) -> Path | None:
        nonlocal done

        line = lines[index]

        selected_voice = voice_map.get(
            line.speaker,
            default_voice
        )

        following = (
            lines[index + 1].start
            if index + 1 < len(lines)
            else None
        )

        slot = timing.slot_length(
            line.start,
            following,
            duration
        )

        clip = await synthesize.synthesize(
            line.english,
            selected_voice,
            1.0,
            clips,
            limit
        )

        if clip:
            speed = timing.tts_speed(
                synthesize.clip_duration(clip),
                slot
            )

            if speed > 1.0:
                clip = await synthesize.synthesize(
                    line.english,
                    selected_voice,
                    speed,
                    clips,
                    limit
                )

        done += 1

        if done % 25 == 0 or done == len(lines):
            log(f"Voiced {done}/{len(lines)} lines")

        return clip

    return await asyncio.gather(
        *(one(i) for i in range(len(lines)))
    )


def _assemble(
    lines: list[Segment],
    spoken: list[Path | None],
    work: Path,
    duration: float,
) -> dict:
    """Mix clips at original timestamps without cumulative delay."""

    timeline = mix.Timeline(work / "dub.wav", duration)

    factors = []
    overruns = []
    overlapping_lines = 0
    voiced = 0

    for index, (line, clip) in enumerate(zip(lines, spoken)):
        if clip is None:
            continue

        following = (
            lines[index + 1].start
            if index + 1 < len(lines)
            else None
        )

        slot = timing.slot_length(
            line.start,
            following,
            duration
        )

        original_clip_duration = synthesize.clip_duration(clip)

        factor = timing.stretch_factor(
            original_clip_duration,
            slot,
            line.duration
        )

        fitted = mix.stretch(
            clip,
            factor,
            work / f"stretched_{index}.wav"
        )

        final_duration = synthesize.clip_duration(fitted)

        overrun = max(0.0, final_duration - slot)

        if overrun > 0.05:
            overlapping_lines += 1

        overruns.append(overrun)
        factors.append(factor)

        # Preserve the original timestamp.
        # Overlapping clips are mixed instead of shifting later speech.
        timeline.add(fitted, line.start)

        voiced += 1

    timeline.close()

    count = max(voiced, 1)

    return {
        "lines_voiced": voiced,
        "scheduled_on_original_timestamp_percent": 100.0,
        "overlapping_lines": overlapping_lines,
        "max_overrun_seconds": round(
            max(overruns, default=0.0),
            2
        ),
        "average_stretch": round(
            sum(factors) / count,
            3
        ),
    }
