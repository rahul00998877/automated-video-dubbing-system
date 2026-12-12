"""Stage 1: get the video and a speech-recognition friendly copy of its audio."""
import shutil
from pathlib import Path

from .config import Config
from .utils import DubError, log, run_cmd


def fetch_video(cfg: Config, work: Path) -> Path:
    video = work / "source.mp4"
    if video.exists():
        log("Video already downloaded")
        return video

    local = Path(cfg.source)
    if local.is_file():
        shutil.copy(local, video)
        return video

    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError

    options = {
        # H.264 + AAC plays everywhere and can be copied into MP4 untouched
        "format": "bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/b[ext=mp4]/bv*+ba",
        "merge_output_format": "mp4",
        "outtmpl": str(work / "source.%(ext)s"),
        "noplaylist": True,
    }
    if cfg.cookies_from_browser:
        options["cookiesfrombrowser"] = (cfg.cookies_from_browser,)
    try:
        with YoutubeDL(options) as ydl:
            ydl.download([cfg.source])
    except DownloadError as err:
        raise DubError(f"Download failed: {err}\nUpdate yt-dlp, check that Deno is "
                       "installed, or try --cookies-from-browser chrome")
    if not video.exists():
        raise DubError("Download finished but no MP4 was produced")
    return video


def extract_audio(video: Path, work: Path) -> Path:
    audio = work / "audio16k.wav"
    if not audio.exists():
        partial = work / "audio16k.part.wav"
        run_cmd(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
                 str(partial)])
        partial.replace(audio)
    return audio
