import functools
import subprocess
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import cv2
import imageio_ffmpeg
import pytest

import app as server
from coach import download


class Files(SimpleHTTPRequestHandler):
    def log_message(self, *a): pass


@pytest.fixture
def site(tmp_path, monkeypatch):
    web = tmp_path / "web"
    web.mkdir()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=60:d=2",
                    "-f", "lavfi", "-i", "sine=d=2", "-pix_fmt", "yuv420p", "-shortest", str(web / "match.mp4")], check=True)
    (web / "fake.mp4").write_bytes(b"not a video" * 100)
    (web / "page.html").write_text("<html><title>Nothing here</title></html>")
    monkeypatch.setattr(server, "VIDEOS", tmp_path / "videos")
    monkeypatch.setattr(server, "OUTPUTS", tmp_path / "outputs")
    http = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Files, directory=str(web)))
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}"
    http.shutdown()


def run(url):
    client = server.app.test_client()
    match_id = client.post("/api/links", json={"url": url}).get_json()["id"]
    for _ in range(200):
        job = client.get(f"/api/links/{match_id}").get_json()
        if job["state"] != "running":
            return client, match_id, job
        time.sleep(.05)
    raise AssertionError("download never finished")


def test_link_becomes_a_match_like_an_upload(site, tmp_path):
    client, match_id, job = run(site + "/match.mp4")
    assert job["state"] == "done", job
    video = tmp_path / "videos" / f"{match_id}.mp4"
    assert cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) == 60
    probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(video)], capture_output=True, text=True).stderr
    assert "Audio:" in probe
    assert client.get(f"/api/matches/{match_id}/status").get_json()["state"] == "new"
    assert client.get(f"/files/{match_id}/first.jpg").status_code == 200
    assert client.get("/api/matches").get_json()[0]["id"] == match_id


@pytest.mark.parametrize("path", ["/missing.mp4", "/page.html", "/fake.mp4"])
def test_failed_links_explain_and_leave_nothing(site, tmp_path, path):
    _, _, job = run(site + path)
    assert job["state"] == "failed" and len(job["message"]) > 10 and "Traceback" not in job["message"]
    assert list((tmp_path / "videos").iterdir()) == []
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("url", ["", "match.mp4", "file:///etc/passwd", "https://", "https://a b", None, 5])
def test_bad_links_are_refused(url):
    assert server.app.test_client().post("/api/links", json={"url": url}).status_code == 400


def test_quality_prefers_1080p_high_frame_rate_h264():
    from yt_dlp import YoutubeDL
    def f(i, h, fps, v): return {"format_id": i, "url": "http://x/" + i, "ext": "mp4", "height": h, "width": h * 16 // 9,
                                 "fps": fps, "vcodec": v, "acodec": "none"}
    audio = {"format_id": "a", "url": "http://x/a", "ext": "m4a", "vcodec": "none", "acodec": "mp4a"}
    formats = [audio, f("4k", 2160, 60, "av01"), f("hd30", 1080, 30, "avc1"), f("hd60av1", 1080, 60, "av01"),
               f("hd60", 1080, 60, "avc1"), f("sd", 480, 60, "avc1")]
    y = YoutubeDL({"quiet": True, "format": "bv*+ba/b", "format_sort": download.QUALITY})
    info = y.process_ie_result({"id": "1", "title": "t", "extractor": "x", "formats": formats}, download=False)
    assert info["format_id"] == "hd60+a"
