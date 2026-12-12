
"""Group timed words into sentence-like lines."""

from .config import MAX_PAUSE, MAX_UTTERANCE
from .models import Segment, Word

SENTENCE_END = (".", "?", "!", "।", "॥", "。", "？", "！", "؟")


def build_segments(
    words: list[Word],
    speaker_ids: list[str | None] | None = None
) -> list[Segment]:
    """Group words into sentences without mixing different speakers."""

    if speaker_ids is not None and len(speaker_ids) != len(words):
        raise ValueError(
            "The number of speaker IDs must match the number of words."
        )

    segments: list[Segment] = []
    current: list[Word] = []
    current_speaker: str | None = None

    def flush() -> None:
        nonlocal current_speaker

        text = "".join(w.text for w in current).strip()

        if text:
            segments.append(
                Segment(
                    id=len(segments),
                    start=current[0].start,
                    end=current[-1].end,
                    text=text,
                    speaker=current_speaker
                )
            )

        current.clear()
        current_speaker = None

    for index, word in enumerate(words):
        speaker = speaker_ids[index] if speaker_ids is not None else None

        if current:
            long_pause = word.start - current[-1].end > MAX_PAUSE
            too_long = word.end - current[0].start > MAX_UTTERANCE
            speaker_changed = speaker != current_speaker

            if long_pause or too_long or speaker_changed:
                flush()

        if not current:
            current_speaker = speaker

        current.append(word)

        if word.text.strip().endswith(SENTENCE_END):
            flush()

    flush()

    return segments
