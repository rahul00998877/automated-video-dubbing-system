"""Small shared helpers: logging, subprocesses and JSON caching."""
import json
import subprocess
import time
from pathlib import Path

_START = time.time()


class DubError(Exception):
    """An error with a message the user can act on."""


def log(message: str) -> None:
    minutes, seconds = divmod(int(time.time() - _START), 60)
    print(f"[{minutes:02d}:{seconds:02d}] {message}", flush=True)


def run_cmd(cmd: list[str]) -> str:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        raise DubError(f"'{cmd[0]}' is not installed or not on PATH")
    if result.returncode != 0:
        raise DubError(f"{cmd[0]} failed:\n{result.stderr[-1500:]}")
    return result.stdout


def media_duration(path: Path) -> float:
    out = run_cmd(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                   "-of", "default=nw=1:nk=1", str(path)])
    return float(out.strip())


def save_json(path: Path, data) -> None:
    """Write via a temp file so a crash never leaves a half-written cache."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
