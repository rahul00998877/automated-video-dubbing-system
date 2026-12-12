
"""Stage 4: turn English lines into speech clips with edge-tts."""

import asyncio
import hashlib
from pathlib import Path

from .config import SAMPLE_RATE, TTS_CONCURRENCY
from .utils import DubError, media_duration, run_cmd

TRIM = "silenceremove=start_periods=1:start_threshold=-45dB"
TRIM_BOTH_ENDS = f"{TRIM},areverse,{TRIM},areverse"

_clip_locks: dict[str, asyncio.Lock] = {}


async def synthesize(
    text: str,
    voice: str,
    speed: float,
    folder: Path,
    limit: asyncio.Semaphore
) -> Path | None:

    if not any(ch.isalnum() for ch in text):
        return None

    rate = f"{round((speed - 1) * 100):+d}%"

    key = hashlib.sha1(
        f"{voice}|{rate}|{text}".encode("utf-8")
    ).hexdigest()[:16]

    wav = folder / f"{key}.wav"

    if key not in _clip_locks:
        _clip_locks[key] = asyncio.Lock()

    async with _clip_locks[key]:

        if wav.exists():
            return wav

        import edge_tts

        folder.mkdir(parents=True, exist_ok=True)

        mp3 = folder / f"{key}.mp3"
        partial = folder / f"{key}.part.wav"

        async with limit:
            try:
                for attempt in range(5):
                    try:
                        await edge_tts.Communicate(
                            text, voice, rate=rate
                        ).save(str(mp3))
                        break
                    except Exception as err:
                        if attempt == 4:
                            raise DubError(
                                f"edge-tts failed: {err}. "
                                "Finished clips are cached."
                            ) from err

                        await asyncio.sleep(2 ** attempt * 2)

                await asyncio.to_thread(
                    run_cmd,
                    [
                        "ffmpeg", "-y",
                        "-i", str(mp3),
                        "-af", TRIM_BOTH_ENDS,
                        "-ac", "1",
                        "-ar", str(SAMPLE_RATE),
                        str(partial)
                    ]
                )

                partial.replace(wav)

            finally:
                for temp_file in (mp3, partial):
                    try:
                        temp_file.unlink(missing_ok=True)
                    except PermissionError:
                        pass

        return wav


def new_limit() -> asyncio.Semaphore:
    return asyncio.Semaphore(TTS_CONCURRENCY)


def clip_duration(path: Path) -> float:
    return media_duration(path)
