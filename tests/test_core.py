import wave

import numpy as np
import pytest

from dubber import mix, segment, timing, translate, voice
from dubber.config import MAX_ATEMPO, MIN_ATEMPO, SAMPLE_RATE
from dubber.models import Word


def make_clip(path, seconds):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(bytes(int(seconds * SAMPLE_RATE) * 2))
    return path


def test_segments_split_on_punctuation_and_pause():
    words = [Word(0, 0.5, " Hallo"), Word(0.5, 1, " Welt."), Word(1.1, 1.5, " Wie"),
             Word(3.0, 3.5, " geht's")]
    assert [s.text for s in segment.build_segments(words)] == ["Hallo Welt.", "Wie", "geht's"]


def test_long_speech_is_capped():
    words = [Word(i, i + 1, " la") for i in range(30)]
    assert all(s.duration <= 12 for s in segment.build_segments(words))


def test_timing_limits():
    assert timing.tts_speed(2.0, 3.0) == 1.0
    assert timing.stretch_factor(10, 2, 2) == MAX_ATEMPO
    assert timing.stretch_factor(1, 5, 4) == MIN_ATEMPO
    assert timing.stretch_factor(3, 3.5, 3) == 1.0


def test_timeline_keeps_length_and_never_overlaps(tmp_path):
    clip = make_clip(tmp_path / "c.wav", 2.0)
    timeline = mix.Timeline(tmp_path / "out.wav", 6.0)
    assert timeline.add(clip, 1.0) == 0
    assert timeline.add(clip, 2.0) == pytest.approx(1.0)  # pushed back, not overlapped
    timeline.close()
    with wave.open(str(tmp_path / "out.wav")) as w:
        assert w.getnframes() == 6 * SAMPLE_RATE


def test_translation_reply_must_be_complete():
    assert translate.parse_reply('```json\n{"0": "Hi"}\n```', ["0"]) == {"0": "Hi"}
    with pytest.raises(ValueError):
        translate.parse_reply('{"0": "Hi"}', ["0", "1"])


@pytest.mark.parametrize("hz", [110, 220])
def test_pitch_estimate(hz):
    t = np.arange(16000) / 16000
    tone = (8000 * np.sin(2 * np.pi * hz * t)).astype(np.int16)
    assert voice.estimate_pitch(tone, 16000) == pytest.approx(hz, rel=0.03)
