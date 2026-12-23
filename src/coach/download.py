"""Fetch one match video from a link."""
import re
from urllib.parse import urlparse

import imageio_ffmpeg

MAX_BYTES = 8 * 1024 ** 3  # same limit as an upload

# "res" is the shorter side, so upright phone videos are handled too. Frame rate
# outranks codec, and H.264 is preferred because OpenCV and every browser can read it.
QUALITY = ["res:1080", "fps", "vcodec:h264", "acodec:aac", "ext:mp4:m4a"]

REASONS = [
    (r"needs to be reloaded|nsig|sabr|requested format is not available|only images",
     "This site has changed and the app's downloader (yt-dlp) is too old for it. "
     "Upload the file instead, or update yt-dlp as described in the README."),
    (r"unsupported url", "No video was found at that link. Paste the link to the video's own page."),
    (r"private|log ?in|sign in|cookies|members[- ]only|registered users",
     "That site wants a sign-in or blocked the download. Download the video yourself and upload the file."),
    (r"drm", "That video is copy-protected and can't be downloaded."),
    (r"not available in your|geo", "That video isn't available in your region."),
    (r"unavailable|removed|does not exist|not found|404|410", "That video is unavailable. Check the link."),
    (r"resolve|timed? ?out|connection|network|unreachable", "Couldn't reach that site. Check the link and your internet."),
    (r"403|forbidden|429|too many requests", "That site refused the download. Try later, or upload the file instead."),
    (r"no space left", "There isn't enough free disk space for that video."),
]


def check_link(url):
    url = url.strip() if isinstance(url, str) else ""
    try:
        parts = urlparse(url)
        valid = parts.scheme in ("http", "https") and parts.hostname
    except ValueError:
        valid = False
    if not valid or re.search(r"\s", url):
        raise ValueError("Paste a full video link, starting with https://")
    return url


def explain(error):
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(error)).replace("ERROR: ", "").strip()
    for pattern, message in REASONS:
        if re.search(pattern, text, re.I):
            return message
    return "The video couldn't be downloaded: " + text.split("\n")[0][:200]


class _Quiet:
    def debug(self, message): pass
    info = debug

    def warning(self, message): print("yt-dlp:", message)
    error = warning


def fetch(url, folder, stem, progress=lambda f, m: None):
    """Download the video at `url` to folder/stem.<ext>. Returns (path, title)."""
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError

    done = {}  # bytes so far; picture and sound usually arrive as separate files
    expected = {}

    def on_progress(d):
        name = d.get("filename")
        done[name] = d.get("downloaded_bytes") or 0
        expected[name] = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
        if done[name] > MAX_BYTES:
            raise ValueError("That video is larger than 8 GB.")
        total = max(sum(expected.values()), planned["bytes"])
        got = sum(done.values())
        progress(min(.99, got / total) if total else None, f"Downloading ({got / 1e6:.0f} MB)")

    def on_finish(d):
        if d["status"] == "started":
            progress(.99, "Joining picture and sound")

    planned = {"bytes": 0}
    options = {
        "format": "bv*+ba/b", "format_sort": QUALITY, "merge_output_format": "mp4/mkv",
        "noplaylist": True, "playlist_items": "1:2", "extract_flat": "in_playlist",
        "js_runtimes": {"deno": {}, "node": {}},  # newer yt-dlp needs one of these for YouTube
        "outtmpl": {"default": str(folder / f"{stem}.%(ext)s")},
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
        "logger": _Quiet(), "progress_hooks": [on_progress], "postprocessor_hooks": [on_finish],
        "noprogress": True, "socket_timeout": 20, "retries": 3, "cachedir": False,
    }
    progress(None, "Looking up the video")
    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)
            if info and "entries" in info:
                entries = [e for e in info["entries"] if e]
                if len(entries) != 1:
                    raise ValueError("That link has several videos. Open the one you want and paste its link."
                                     if entries else "No video was found at that link.")
                info = entries[0]
                if info.get("_type") in ("url", "url_transparent"):
                    info = ydl.extract_info(info["url"], download=False)
            if not info:
                raise ValueError("No video was found at that link.")
            if info.get("is_live") or info.get("live_status") == "is_upcoming":
                raise ValueError("That is a live stream. Try again once it has finished.")
            parts = info.get("requested_formats") or [info]
            planned["bytes"] = sum(p.get("filesize") or p.get("filesize_approx") or 0 for p in parts)
            if planned["bytes"] > MAX_BYTES:
                raise ValueError("That video is larger than 8 GB.")
            if all(p.get("vcodec") == "none" for p in parts):
                raise ValueError("That link only has sound, no video.")
            result = ydl.process_ie_result(info, download=True)
            files = result.get("requested_downloads") or []
        path = folder / (files[0]["filepath"] if files else "")
        if not files or not path.is_file():
            raise ValueError("The video couldn't be downloaded.")
        return path, info.get("title") or "Video from link"
    except BaseException as e:
        for leftover in folder.glob(f"{stem}*"):  # stem is a fresh random id
            leftover.unlink()
        if isinstance(e, (DownloadError, OSError)):
            raise ValueError(explain(e)) from e
        raise
