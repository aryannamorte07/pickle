"""Pickleball Coach. Run with: python src/app.py, then open http://127.0.0.1:5050"""
import json
import re
import threading
import traceback
import uuid
from pathlib import Path

import cv2
from flask import Flask, abort, jsonify, request, send_from_directory

from coach import download, pipeline, shots, vision
from coach.court import Court, ideal_position
from coach.feedback import build_report

ROOT = Path(__file__).resolve().parents[1]
VIDEOS, OUTPUTS = ROOT / "videos", ROOT / "outputs"
ALLOWED = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 ** 3
jobs = {}  # progress of running analyses; finished ones live on disk
downloads = {}  # progress of videos being fetched from links
one_at_a_time = threading.Lock()
saving = threading.Lock()


@app.errorhandler(ValueError)
def bad_value(e):
    return jsonify(error=str(e)), 400


def folder(match_id):
    if not re.fullmatch(r"[0-9a-f]{32}", match_id) or not (OUTPUTS / match_id).is_dir():
        abort(404)
    return OUTPUTS / match_id


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/api/matches")
def matches():
    found = []
    for p in OUTPUTS.glob("*/match.json"):
        found.append({"id": p.parent.name, "name": load(p)["name"], "added": p.stat().st_mtime,
                      "ready": (p.parent / "analysis.json").exists()})
    return jsonify(sorted(found, key=lambda m: -m["added"]))


@app.post("/api/matches")
def upload():
    file = request.files.get("video")
    ext = Path(file.filename or "").suffix.lower() if file else ""
    if ext not in ALLOWED:
        raise ValueError("Please choose a video file (MP4 or MOV works best).")
    match_id = uuid.uuid4().hex
    VIDEOS.mkdir(exist_ok=True)
    video = VIDEOS / (match_id + ext)
    file.save(video)
    add_match(match_id, video, file.filename)
    return jsonify(id=match_id, name=file.filename)


def add_match(match_id, video, name):
    """Register a saved video, however it arrived. Unreadable ones are removed."""
    try:
        cap = vision.open_video(video)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise ValueError("That video could not be read.")
    except ValueError:
        video.unlink()
        raise
    out = OUTPUTS / match_id
    out.mkdir(parents=True)
    cv2.imwrite(str(out / "first.jpg"), vision.shrink(frame))
    (out / "match.json").write_text(json.dumps({"name": name, "video": video.name}))


@app.post("/api/links")
def from_link():
    url = download.check_link((request.get_json() or {}).get("url"))
    match_id = uuid.uuid4().hex
    VIDEOS.mkdir(exist_ok=True)
    job = downloads[match_id] = {"state": "running", "progress": None, "message": "Starting"}

    def work():
        try:
            video, title = download.fetch(url, VIDEOS, match_id, lambda f, m: job.update(progress=f, message=m))
            add_match(match_id, video, title)
            job.update(state="done", progress=1)
        except ValueError as e:
            job.update(state="failed", message=str(e))
        except Exception:
            traceback.print_exc()
            job.update(state="failed", message="The video couldn't be downloaded. Details are in the terminal.")

    threading.Thread(target=work, daemon=True).start()
    return jsonify(id=match_id)


@app.get("/api/links/<match_id>")
def link_status(match_id):
    if match_id not in downloads:
        abort(404)
    return jsonify(downloads[match_id])


@app.post("/api/court")
def court_preview():
    """Project the painted lines so the user can check their corners."""
    body = request.get_json()
    w, h = body["size"]
    lines = Court([[x * w, y * h] for x, y in body["corners"]]).guide_lines()
    return jsonify([[[x / w, y / h] for x, y in line] for line in lines])


@app.post("/api/matches/<match_id>/analyse")
def analyse(match_id):
    out = folder(match_id)
    body = request.get_json()
    Court([[x * 1000, y * 1000] for x, y in body["corners"]])  # reject bad corners before starting
    if jobs.get(match_id, {}).get("state") == "running":
        return jsonify(ok=True)
    job = jobs[match_id] = {"state": "running", "progress": 0, "message": "Waiting to start"}
    video = VIDEOS / load(out / "match.json")["video"]

    def work():
        with one_at_a_time:
            try:
                pipeline.analyse(video, body["corners"], bool(body["doubles"]), out,
                                 lambda f, m: job.update(progress=round(f, 3), message=m))
                (out / "corrections.json").unlink(missing_ok=True)  # they refer to the old shot list
                job["state"] = "done"
            except Exception as e:
                traceback.print_exc()
                job.update(state="failed", message=str(e))

    threading.Thread(target=work, daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/matches/<match_id>/status")
def status(match_id):
    out = folder(match_id)
    if match_id in jobs:
        return jsonify(jobs[match_id])
    return jsonify(state="done" if (out / "analysis.json").exists() else "new", progress=0, message="")


def _analysis(out):
    data = load(out / "analysis.json")
    if data is None:
        abort(404)
    return data


@app.get("/api/matches/<match_id>")
def match(match_id):
    out = folder(match_id)
    data = _analysis(out)
    counts = {}
    for s in data["shots"]:
        counts[s["player"]] = counts.get(s["player"], 0) + 1
    players = [{"id": p, "label": v["label"], "seen": v["seen"], "shots": counts.get(p, 0),
                "photo": (out / f"player_{p}.jpg").exists()} for p, v in data["players"].items()]
    return jsonify(name=load(out / "match.json")["name"], players=players, shot_types=shots.SHOT_TYPES,
                   **{k: data[k] for k in ("doubles", "fps", "duration", "has_sound", "ball_seen")})


@app.get("/api/matches/<match_id>/report/<player>")
def report(match_id, player):
    out = folder(match_id)
    data = _analysis(out)
    if player not in data["players"]:
        abort(404)
    named = shots.classify(data["shots"], load(out / "corrections.json", {}))
    return jsonify(build_report(data, named, player))


@app.post("/api/matches/<match_id>/shots/<int:shot>")
def correct(match_id, shot):
    out = folder(match_id)
    if shot >= len(_analysis(out)["shots"]):
        abort(404)
    body, fix = request.get_json(), {}
    if "type" in body:
        if body["type"] not in shots.SHOT_TYPES:
            raise ValueError("Unknown shot type.")
        fix["type"] = body["type"]
    if "paddle" in body:
        fix["paddle"] = {"along": max(-7.5, min(7.5, float(body["paddle"]["along"]))),
                         "across": max(-6.0, min(6.0, float(body["paddle"]["across"]))), "error": 0, "source": "you"}
    with saving:
        saved = load(out / "corrections.json", {})
        saved.setdefault(str(shot), {}).update(fix)
        (out / "corrections.json").write_text(json.dumps(saved))
    return jsonify(ok=True)


@app.post("/api/position")
def position():
    b = request.get_json()
    x, y = ideal_position(float(b["x"]), max(23.0, float(b["y"])), bool(b["doubles"]), bool(b.get("on_left", True)),
                          bool(b.get("stay_back")))
    return jsonify(x=x, y=y)


@app.get("/files/<match_id>/<name>")
def files(match_id, name):
    return send_from_directory(folder(match_id), name)


@app.get("/video/<match_id>")
def video(match_id):
    return send_from_directory(VIDEOS, load(folder(match_id) / "match.json")["video"], conditional=True)


def warm_up():
    """Loading these takes minutes the first time on a new install, so start early."""
    import librosa  # noqa: F401
    import ultralytics  # noqa: F401
    import yt_dlp  # noqa: F401


if __name__ == "__main__":
    threading.Thread(target=warm_up, daemon=True).start()
    app.run(host="127.0.0.1", port=5050, threaded=True)
