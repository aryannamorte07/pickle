"""Find who hit the ball and when, then describe each shot."""
import subprocess
import tempfile

import numpy as np

from .court import KITCHEN_LINE, NET, to_own

RALLY_GAP = 3.5  # seconds without a hit that ends a rally
SHOT_TYPES = ["serve", "return", "drop", "drive", "dink", "speed-up", "overhead", "lob", "other"]
L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 5, 6, 9, 10


def audio_pops(path):
    """Times of sharp paddle-like sounds. Empty if there is no sound."""
    import imageio_ffmpeg
    import librosa
    with tempfile.NamedTemporaryFile(suffix=".wav") as wav:
        done = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-i", str(path), "-vn",
                               "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", wav.name],
                              capture_output=True, stdin=subprocess.DEVNULL)
        if done.returncode != 0:
            return np.array([])
        y, sr = librosa.load(wav.name, sr=None)
    if len(y) < sr or np.abs(y).max() < 1e-4:
        return np.array([])
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256, fmin=700, fmax=5000)
    return librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=256, units="time",
                                      delta=.12, wait=int(.12 * sr / 256))


def _wrist_distance(ball, track):
    """Ball to nearest wrist, in body heights, per frame."""
    height = track["box"][:, 3] - track["box"][:, 1]
    wrists = track["kpts"][:, [L_WRIST, R_WRIST]]
    d = np.linalg.norm(wrists[:, :, :2] - ball[:, None], axis=2)
    d = np.where(wrists[:, :, 2] > .2, d, np.inf)
    d = np.where(np.isnan(d), np.inf, d)
    return d.min(axis=1) / height


def _swing_speed(track, times):
    """Fastest wrist relative to the body, in body heights per second."""
    height = track["box"][:, 3] - track["box"][:, 1]
    centre = (track["box"][:, :2] + track["box"][:, 2:]) / 2
    rel = (track["kpts"][:, [L_WRIST, R_WRIST], :2] - centre[:, None]) / height[:, None, None]
    speed = np.linalg.norm(np.gradient(rel, times, axis=0), axis=2).max(axis=1)
    return np.nan_to_num(speed)


def find_hits(data, pops):
    times, ball, fps = data["times"], data["ball"], data["fps"]
    names = list(data["players"])
    dist = np.array([np.nan_to_num(_wrist_distance(ball, data["players"][n]), nan=np.inf) for n in names])
    swing = np.array([_swing_speed(data["players"][n], times) for n in names])
    k = max(2, round(.07 * fps))
    hits = []
    for p, name in enumerate(names):
        for i in range(k, len(times) - k):
            near = dist[p, i - k:i + k + 1]
            if dist[p, i] > .4 or dist[p, i] > near.min() or dist[p, i] > dist[:, i].min():
                continue
            before, after = ball[i] - ball[i - k], ball[i + k] - ball[i]
            if np.isnan(before).any() or np.isnan(after).any():
                turned = False
            else:
                a, b = np.linalg.norm(before), np.linalg.norm(after)
                turned = max(a, b) > 3 and (np.dot(before, after) < .5 * a * b or max(a, b) > 2.5 * min(a, b))
            heard = len(pops) > 0 and np.abs(pops - times[i]).min() < .12
            if turned or heard:
                conf = .9 if turned and heard else .6 if turned else .5
                hits.append({"frame": i, "player": name, "conf": conf, "ball_seen": True})
    # If the microphone picks up most hits, a silent one is probably a tracking slip
    # (typically between rallies). If it doesn't, sound can't be used to rule hits out.
    heard = [h for h in hits if h["conf"] != .6]
    if len(heard) >= .7 * len(hits):
        hits = heard
    # The ball was lost, but there was a pop while somebody swung
    for t in pops:
        i = int(np.searchsorted(times, t))
        lo, hi = max(0, i - round(.12 * fps)), min(len(times), i + round(.12 * fps) + 1)
        if hi - lo < 2 or not np.isnan(ball[lo:hi]).all():
            continue
        peak = swing[:, lo:hi].max(axis=1)
        p = int(peak.argmax())
        if 2.5 < peak[p] < 25:
            hits.append({"frame": min(i, len(times) - 1), "player": names[p], "conf": .3, "ball_seen": False})

    # One ball: hits can't overlap, and one side can't hit twice in a row
    hits.sort(key=lambda h: h["frame"])
    kept = []
    for h in hits:
        while kept:
            gap = times[h["frame"]] - times[kept[-1]["frame"]]
            same = h["player"].split("_")[0] == kept[-1]["player"].split("_")[0]
            if gap >= (.9 if same else .2):
                kept.append(h)
                break
            if h["conf"] <= kept[-1]["conf"]:
                break
            kept.pop()
        else:
            kept.append(h)
    return kept


def paddle_contact(data, hit):
    """Where on the paddle the ball was, or None when the video can't show it.

    Returned in inches from the middle of the paddle face: `along` is positive
    towards the tip, `across` towards an edge.
    """
    i, track = hit["frame"], data["players"][hit["player"]]
    if not hit["ball_seen"]:
        return None
    # A player is roughly 66 inches tall, which gives a scale where they stand
    top, bottom = track["box"][:, 1], track["box"][:, 3]
    around = slice(max(0, i - 15), i + 16)
    px_per_inch = np.nanmedian(bottom[around] - top[around]) / 66
    if not px_per_inch * 8 >= 14:  # paddle face under 14 px wide
        return None
    measured = data["ball_measured"]
    best = None
    for f in range(max(1, i - 2), min(len(measured) - 1, i + 3)):
        if np.isnan(measured[f]).any():
            continue
        wrists = track["kpts"][f, [L_WRIST, R_WRIST], :2]
        for x1, y1, x2, y2 in data["rackets"][f]:
            centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            reach = np.linalg.norm(wrists - centre, axis=1)
            if np.isnan(reach).any() or reach.min() > 18 * px_per_inch or reach.min() < 1:
                continue
            axis = (centre - wrists[reach.argmin()]) / reach.min()
            half = np.array([(x2 - x1) / 2, (y2 - y1) / 2])
            to_tip = min(h / abs(a) for h, a in zip(half, axis) if abs(a) > 1e-6)
            face = centre + axis * (to_tip - 5.5 * px_per_inch)
            offset = (measured[f] - face) / px_per_inch
            along = float(offset @ axis)
            across = float(offset @ np.array([-axis[1], axis[0]]))
            size = np.hypot(along, across)
            if best is None or size < best[0]:
                steps = [np.linalg.norm(measured[f] - measured[g]) for g in (f - 1, f + 1)
                         if not np.isnan(measured[g]).any()]
                # Contact can fall between frames, so half a step is the unavoidable error
                error = min(steps) / 2 / px_per_inch if steps else np.inf
                best = (size, along, across, error)
    if best is None or best[3] > 4 or abs(best[1]) > 7.5 or abs(best[2]) > 6:
        return None
    return {"along": round(best[1], 1), "across": round(best[2], 1),
            "error": round(max(1.0, float(best[3])), 1), "source": "video"}


def paddle_zone(c):
    if c is None:
        return None
    if np.hypot(c["along"] / 3, c["across"] / 2.2) <= 1:
        return "sweet spot"
    if abs(c["across"]) / 4 > abs(c["along"]) / 5.5:
        return "edge"
    return "tip" if c["along"] > 0 else "throat"


def describe(data, hits):
    """Raw facts for every hit; classify() adds the interpretation."""
    times = data["times"]
    out = []
    for n, h in enumerate(hits):
        i, track = h["frame"], data["players"][h["player"]]
        if np.isnan(track["pos"][i]).any():
            continue
        side = h["player"].split("_")[0]
        x, y = to_own(track["pos"][i], side)
        box, kp = track["box"][i], track["kpts"][i]
        shot = {"t": round(float(times[i]), 2), "frame": int(i), "player": h["player"], "conf": h["conf"],
                "x": round(float(x), 1), "y": round(float(y), 1), "height": None, "arm": None, "across_body": None,
                "paddle": paddle_contact(data, h)}
        if h["ball_seen"]:
            b = data["ball"][i]
            shot["height"] = round(float((box[3] - b[1]) / (box[3] - box[1])), 2)
            d = np.linalg.norm(kp[[L_WRIST, R_WRIST], :2] - b, axis=1)
            shot["arm"] = "left" if d[0] < d[1] else "right"
            shoulders = kp[R_SHOULDER, :2] - kp[L_SHOULDER, :2]
            width = np.linalg.norm(shoulders)
            if width > .12 * (box[3] - box[1]):
                mid = (kp[R_SHOULDER, :2] + kp[L_SHOULDER, :2]) / 2
                shot["across_body"] = "right" if (b - mid) @ shoulders > 0 else "left"
        w = max(1, round(.15 * data["fps"]))
        a, z = max(0, i - w), min(len(times) - 1, i + w)
        move = np.linalg.norm(track["pos"][z] - track["pos"][a]) / (times[z] - times[a])
        shot["moving"] = None if np.isnan(move) else round(float(move), 1)
        shot["everyone"] = {p: [round(float(v), 1) for v in tr["pos"][i]]
                            for p, tr in data["players"].items() if not np.isnan(tr["pos"][i]).any()}
        out.append(shot)
    return out


def classify(shots, overrides=None):
    """Group shots into rallies and name them. `overrides` holds the user's corrections."""
    overrides = overrides or {}
    shots = [dict(s) for s in shots]
    rally, number = 0, 0
    for n, s in enumerate(shots):
        if n == 0 or s["t"] - shots[n - 1]["t"] > RALLY_GAP:
            rally += 1
            # Joining mid-rally or missing the serve would make shot numbers wrong
            number = 1 if s["y"] < 4 else None
        elif number is not None:
            number += 1
        s.update(id=n, rally=rally, number=number)

    arms = {}
    for s in shots:
        if s["arm"]:
            arms.setdefault(s["player"], []).append(s["arm"])
    hand = {p: max(set(a), key=a.count) for p, a in arms.items()}

    for n, s in enumerate(shots):
        nxt = shots[n + 1] if n + 1 < len(shots) and shots[n + 1]["rally"] == s["rally"] else None
        if nxt and nxt["player"].split("_")[0] == s["player"].split("_")[0]:
            nxt = None  # a hit was missed in between
        s["last"] = n + 1 == len(shots) or shots[n + 1]["rally"] != s["rally"]
        s["flight"] = round(nxt["t"] - s["t"], 2) if nxt else None
        s["speed"] = None
        s["reply_y"] = nxt["y"] if nxt else None
        s["reply_player"] = nxt["player"] if nxt else None
        if nxt:
            across = s["x"] - (20 - nxt["x"])
            along = (NET - s["y"]) + (NET - nxt["y"])
            s["speed"] = round(float(np.hypot(across, along)) / max(s["flight"], .1) * .6818)  # mph, average
        s["type"] = _shot_type(s)
        s["wing"] = None
        if s["across_body"] and s["player"] in hand and s["type"] != "overhead":
            s["wing"] = "forehand" if s["across_body"] == hand[s["player"]] else "backhand"
        fix = overrides.get(str(n), {})
        s["corrected"] = "type" in fix
        s["type"] = fix.get("type", s["type"])
        if "paddle" in fix:
            s["paddle"] = fix["paddle"]
        s["paddle_zone"] = paddle_zone(s["paddle"])
    return shots


def _shot_type(s):
    if s["number"] == 1:
        return "serve"
    if s["number"] == 2:
        return "return"
    if s["height"] is not None and s["height"] > 1.05:
        return "overhead"
    if s["speed"] is None:
        return "other"
    if s["flight"] > 1.6 and s["reply_y"] < 8:
        return "lob"
    at_net = s["y"] > KITCHEN_LINE - 4
    if at_net:
        return "dink" if s["speed"] < 16 else "speed-up"
    return "drop" if s["speed"] < 22 and s["reply_y"] > KITCHEN_LINE - 4 else "drive"
