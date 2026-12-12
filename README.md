# Automated Video Dubbing

Turns a YouTube video (German, French, Hindi, ...) into an English-dubbed MP4.

```mermaid
flowchart LR
  A[URL] --> B[yt-dlp<br>download] --> C[faster-whisper<br>transcribe] --> D[Sentence<br>builder] --> E[Translate<br>Whisper or LLM] --> F[edge-tts<br>voice] --> G[Timing fit] --> H[ffmpeg<br>remux] --> I[English MP4 + SRT]
```

## Setup
Needs Python 3.11+, `ffmpeg`, and Deno (used by yt-dlp for YouTube).

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Usage

    python dub.py "https://www.youtube.com/watch?v=VIDEO_ID"

Better translation with any OpenAI-compatible LLM (Gemini by default):

    export LLM_API_KEY=your-key      # PowerShell: $env:LLM_API_KEY="your-key"
    python dub.py URL --translator llm --model medium

Optional: `LLM_BASE_URL`, `LLM_MODEL`. See `python dub.py --help` for all flags.
Results go to `output/` (video, subtitles, timing report). Re-running the same
command resumes from cached work; `--fresh` starts over.

## Layout

| File | Responsibility |
| --- | --- |
| `dub.py` | Command line |
| `dubber/pipeline.py` | Stage order, progress, report |
| `dubber/download.py` | yt-dlp and audio extraction |
| `dubber/transcribe.py` | Speech to timed words |
| `dubber/segment.py` | Words to sentence lines |
| `dubber/translate.py` | English text |
| `dubber/voice.py` | Voice choice by speaker pitch |
| `dubber/synthesize.py` | Speech clips |
| `dubber/timing.py` | Fit rules |
| `dubber/mix.py` | Audio timeline, remux, subtitles |

## Tests

    python -m pytest

## Known limitations
- One English voice per video (no speaker diarization yet).
- Original background music and effects are not kept.
- No lip sync.
- In `whisper` translation mode, word timestamps are less precise.
