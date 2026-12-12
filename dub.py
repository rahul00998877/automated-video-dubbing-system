"""Command-line entry point: python dub.py <youtube-url>"""
import argparse
import sys

from dubber.config import Config
from dubber.pipeline import run
from dubber.utils import DubError, log


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Dub a video into English.")
    p.add_argument("source", nargs="?", help="YouTube URL or local video file")
    p.add_argument("--model", default="small", help="Whisper model: small, medium, large-v3")
    p.add_argument("--translator", choices=["whisper", "llm"], default="whisper",
                   help="'llm' gives better English but needs LLM_API_KEY")
    p.add_argument("--language", help="source language code (de, fr, hi); auto if omitted")
    p.add_argument("--voice", help="edge-tts voice name; picked automatically if omitted")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--cookies-from-browser", help="e.g. chrome, if YouTube asks you to sign in")
    p.add_argument("--fresh", action="store_true", help="ignore cached work (use for timed runs)")
    args = vars(p.parse_args())
    args["source"] = args["source"] or input("YouTube URL: ").strip()
    return Config(**args)


if __name__ == "__main__":
    try:
        run(parse_args())
    except DubError as err:
        log(f"ERROR: {err}")
        sys.exit(1)
    except KeyboardInterrupt:
        log("Stopped. Run the same command again to resume.")
        sys.exit(130)
