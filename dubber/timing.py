"""Stage 5: make each English line fit where the original line was.

Order of preference:
1. Use the natural pause after the line (free, sounds best).
2. Ask the voice to speak faster (sounds natural).
3. Time-stretch with ffmpeg atempo (small amounts only).
4. If it still does not fit, start the next line slightly late and
   win the time back at the next pause. Words are never cut off.
"""
from .config import MAX_ATEMPO, MAX_TTS_SPEEDUP, MIN_ATEMPO


def slot_length(start: float, next_start: float | None, video_end: float) -> float:
    """Time available: from this line's start until the next line begins."""
    end = video_end if next_start is None else next_start
    return max(end - start, 0.1)


def tts_speed(clip: float, slot: float) -> float:
    """Speaking rate to request on a second synthesis (1.0 = keep first take)."""
    needed = clip / slot
    if needed <= 1.05:
        return 1.0
    return min(needed, MAX_TTS_SPEEDUP)


def stretch_factor(clip: float, slot: float, original: float) -> float:
    """atempo value: above 1 speeds up, below 1 slows down."""
    if clip > slot:
        return min(clip / slot, MAX_ATEMPO)
    if original > 0 and clip < 0.85 * original:
        return max(clip / original, MIN_ATEMPO)
    return 1.0
