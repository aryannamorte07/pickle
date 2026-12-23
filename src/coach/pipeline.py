"""Video in, analysis.json out."""
import json

import numpy as np

from . import shots, vision
from .court import Court


def analyse(video, corners, doubles, out_dir, progress=lambda f, m: None):
    """corners: four [x, y] pairs as fractions of the frame."""
    cap = vision.open_video(video)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("That video could not be read.")
    h, w = vision.shrink(frame).shape[:2]
    court = Court([[x * w, y * h] for x, y in corners])

    progress(.01, "Listening for paddle sounds (slow the first time after installing)")
    pops = shots.audio_pops(video)
    progress(.03, "Tracking players and the ball")
    data = vision.process(video, court, 2 if doubles else 1,
                          lambda f: progress(.03 + .9 * f, "Tracking players and the ball"))
    progress(.94, "Working out the shots")
    found = shots.describe(data, shots.find_hits(data, pops))

    times = data["times"]
    grid = np.arange(times[0], times[-1], .1)
    picks = np.clip(np.searchsorted(times, grid), 0, len(times) - 1)
    players, stills = {}, {}
    for name, tr in data["players"].items():
        seen = ~np.isnan(tr["pos"][:, 0])
        players[name] = {
            "label": _label(name, doubles), "seen": round(float(seen.mean()), 2),
            "track": [[None, None] if np.isnan(p).any() else [round(float(v), 1) for v in p] for p in tr["pos"][picks]]}
        if seen.any():
            heights = np.where(seen, tr["box"][:, 3] - tr["box"][:, 1], -1)
            i = int(heights.argmax())
            stills.setdefault(i, []).append((_pad(tr["box"][i], .1), out_dir / f"player_{name}.jpg"))
    for n, s in enumerate(found):
        s["still"] = f"shot_{n}.jpg"
        stills.setdefault(s["frame"], []).append(
            (_pad(data["players"][s["player"]]["box"][s["frame"]], .35), out_dir / s["still"]))
    vision.save_stills(video, stills)

    ball_seen = float((~np.isnan(data["ball"][:, 0])).mean())
    result = {"doubles": doubles, "fps": round(data["fps"], 1), "duration": round(float(times[-1]), 1),
              "has_sound": len(pops) > 0, "ball_seen": round(ball_seen, 2), "players": players,
              "track_times": [round(float(t), 2) for t in grid], "shots": found}
    (out_dir / "analysis.json").write_text(json.dumps(result))
    progress(1, "Done")
    return result


def _pad(box, amount):
    x1, y1, x2, y2 = box
    m = amount * (y2 - y1)
    return x1 - m, y1 - m, x2 + m, y2 + m


def _label(name, doubles):
    side, number = name.split("_")
    base = "Near side" if side == "near" else "Far side"
    return f"{base}, player {number}" if doubles else f"{base} player"
