"""Turn a video into player tracks, ball positions and paddle boxes."""
from collections import deque
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parents[2] / "models"
MAX_WIDTH = 1920
BALL, RACKET = 32, 38  # COCO classes; a pickleball paddle is closest to "tennis racket"


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("That video could not be opened.")
    return cap


def shrink(frame):
    h, w = frame.shape[:2]
    if w <= MAX_WIDTH:
        return frame
    return cv2.resize(frame, (MAX_WIDTH, round(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)


def _torso_histogram(frame, box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = frame[int(max(y1 + .2 * h, 0)):int(y1 + .5 * h), int(max(x1 + .25 * w, 0)):int(x2 - .25 * w)]
    if crop.size == 0:
        return None
    hist = cv2.calcHist([cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [8, 4, 4],
                        [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, None, 1, 0, cv2.NORM_L1)


class PlayerTracker:
    """Keeps one identity per player.

    Nobody crosses the net during a game, so each side has a fixed number of
    slots. Partners are told apart by movement and shirt colour.
    """

    def __init__(self, court, per_side):
        self.court, self.per_side = court, per_side
        self.slots = {f"{s}_{i+1}": None for s in ("near", "far") for i in range(per_side)}

    def update(self, t, frame, boxes, keypoints):
        found = {}
        if len(boxes) == 0:
            return found
        feet = self.court.project([[(b[0] + b[2]) / 2, b[3]] for b in boxes])
        for side in ("near", "far"):
            dets = [i for i, (x, y) in enumerate(feet)
                    if -5 <= x <= 25 and (-12 <= y < 22 if side == "near" else 22 <= y <= 56)]
            # Too many people: prefer those best inside the court
            dets.sort(key=lambda i: max(0, -feet[i][0], feet[i][0] - 20))
            dets = dets[:self.per_side + 2]
            names = [n for n in self.slots if n.startswith(side)]
            hists = {i: _torso_histogram(frame, boxes[i]) for i in dets}
            best, best_cost = None, np.inf
            options = dets + [None] * self.per_side
            for combo in set(permutations(options, self.per_side)):
                cost = sum(self._cost(n, i, t, feet, hists) for n, i in zip(names, combo))
                if cost < best_cost:
                    best, best_cost = combo, cost
            chosen = dict(zip(names, best))
            if all(self.slots[n] is None for n in names):  # first sighting: number them left to right
                order = sorted((i for i in best if i is not None), key=lambda i: feet[i][0])
                chosen = dict(zip(names, order))
            for name, i in chosen.items():
                if i is None:
                    continue
                old = self.slots[name]
                hist = hists[i]
                if old is not None and old[2] is not None and hist is not None:
                    hist = .95 * old[2] + .05 * hist
                self.slots[name] = (t, feet[i], hist)
                found[name] = (boxes[i], keypoints[i], feet[i])
        return found

    def _cost(self, name, i, t, feet, hists):
        if i is None:
            return 3.0
        slot = self.slots[name]
        if slot is None:
            x = feet[i][0]
            return .5 + max(0, -x, x - 20)
        reach = 3 + 22 * (t - slot[0])
        dist = float(np.linalg.norm(feet[i] - slot[1]))
        if dist > reach:
            return 10.0
        colour = 0.5
        if slot[2] is not None and hists[i] is not None:
            colour = cv2.compareHist(np.float32(slot[2]), np.float32(hists[i]), cv2.HISTCMP_BHATTACHARYYA)
        return dist / max(reach, 5) + 1.2 * colour


def _moving_balls(prev, cur, nxt, frame, size_range, people):
    """Small things that moved, scored by how ball-coloured they are."""
    moved = cv2.min(cv2.absdiff(cur, prev), cv2.absdiff(cur, nxt))
    mask = cv2.dilate((moved > 22).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    lo, hi = size_range
    out = []
    for (x, y, w, h, area), c in zip(stats[1:], centres[1:]):
        if min(w, h) > hi or max(w, h) < lo or max(w, h) > 4 * hi or area < .35 * w * h:
            continue
        patch = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2HSV).reshape(-1, 3)
        ballish = ((patch[:, 0] > 20) & (patch[:, 0] < 48) & (patch[:, 1] > 80) & (patch[:, 2] > 120)).mean()
        score = .08 + .4 * min(1, 2 * ballish)
        if any(b[0] < c[0] < b[2] and b[1] < c[1] < b[3] for b in people):
            score *= .5  # hands, shoes and paddles also move
        out.append((float(c[0]), float(c[1]), float(score)))
    return sorted(out, key=lambda b: -b[2])[:6]


def link_ball(candidates, fps, height):
    """Pick the most ball-like continuous path through per-frame candidates."""
    max_step = .16 * height * 30 / fps
    max_gap = max(3, round(.3 * fps))
    counts = {}
    for c in candidates:
        for x, y, _ in c:
            key = (round(x / 6), round(y / 6))
            counts[key] = counts.get(key, 0) + 1
    static = max(2 * fps, .1 * len(candidates))  # e.g. a spare ball lying by the fence

    nodes, by_frame = [], []
    prefix_best, prefix_node = 0.0, -1
    for f, cands in enumerate(candidates):
        ids = []
        for x, y, s in cands:
            if counts[(round(x / 6), round(y / 6))] > static:
                continue
            best, parent = max(prefix_best - 1.0, 0.0), prefix_node if prefix_best > 1.0 else -1
            for gap in range(1, min(max_gap, f) + 1):
                for j in by_frame[f - gap]:
                    d = np.hypot(x - nodes[j][1], y - nodes[j][2]) / (max_step * gap)
                    if d <= 1:
                        val = nodes[j][3] - .3 * d - .05 * (gap - 1)
                        if val > best:
                            best, parent = val, j
            ids.append(len(nodes))
            nodes.append((f, x, y, best + s + .05, parent))
        by_frame.append(ids)
        for j in ids:
            if nodes[j][3] > prefix_best:
                prefix_best, prefix_node = nodes[j][3], j
    path = np.full((len(candidates), 2), np.nan)
    j = prefix_node
    while j >= 0:
        path[nodes[j][0]] = nodes[j][1:3]
        j = nodes[j][4]
    return path


def fill_gaps(values, times, max_gap):
    """Linear interpolation along axis 0, but only across short gaps."""
    values = values.copy()
    flat = values.reshape(len(values), -1)
    good = np.where(~np.isnan(flat[:, 0]))[0]
    for a, b in zip(good[:-1], good[1:]):
        if b - a > 1 and times[b] - times[a] <= max_gap:
            w = ((times[a + 1:b] - times[a]) / (times[b] - times[a]))[:, None]
            flat[a + 1:b] = flat[a] * (1 - w) + flat[b] * w
    return flat.reshape(values.shape)


def process(path, court, per_side, progress=lambda f: None):
    import torch
    from ultralytics import YOLO
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    MODELS.mkdir(exist_ok=True)
    pose = YOLO(str(MODELS / "yolo11s-pose.pt"))
    objects = YOLO(str(MODELS / "yolo11s.pt"))

    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    stride = max(1, round(fps / 15))  # people move slowly enough for 15 poses a second
    ball_ft = 2.9 / 12
    size_range = (max(2, .5 * ball_ft * court.px_per_foot(44)), max(6, 3 * ball_ft * court.px_per_foot(0)))

    tracker = PlayerTracker(court, per_side)
    names = list(tracker.slots)
    times, candidates, rackets, frames_seen = [], [], [], []
    window = deque(maxlen=3)
    people, height = [], 0
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if times and stamp <= times[-1]:
            stamp = times[-1] + 1 / fps
        frame = shrink(frame)
        height = frame.shape[0]
        times.append(stamp)
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)

        if index % stride == 0:
            r = pose.predict(frame, imgsz=1280, conf=.25, classes=[0], device=device, verbose=False)[0]
            boxes = r.boxes.xyxy.cpu().numpy()
            kpts = r.keypoints.data.cpu().numpy() if len(boxes) else np.empty((0, 17, 3))
            found = tracker.update(stamp, frame, boxes, kpts)
            frames_seen.append((index, found))
            people = [f[0] for f in found.values()]

        r = objects.predict(frame, imgsz=1280, conf=.08, classes=[BALL, RACKET], device=device, verbose=False)[0]
        balls, paddles = [], []
        for box, cls, conf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            if int(cls) == BALL:
                if max(box[2] - box[0], box[3] - box[1]) <= 2 * size_range[1]:
                    balls.append((float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2), .4 + float(conf)))
            else:
                paddles.append(box.tolist())
        candidates.append(balls)
        rackets.append(paddles)

        # Motion needs the following frame too, so it is worked out one frame late
        window.append((gray, frame))
        if len(window) == 3:
            (a, _), (b, mid), (c, _) = window
            candidates[index - 1] += _moving_balls(a, b, c, mid, size_range, people)
        index += 1
        if index % 10 == 0:
            progress(min(1, index / total))
    cap.release()
    if index < fps:
        raise ValueError("The video is too short to analyse.")

    times = np.array(times)
    tracks = {}
    for name in names:
        box, kp, pos = np.full((index, 4), np.nan), np.full((index, 17, 3), np.nan), np.full((index, 2), np.nan)
        for i, found in frames_seen:
            if name in found:
                box[i], kp[i], pos[i] = found[name]
        tracks[name] = {k: fill_gaps(v, times, .6) for k, v in (("box", box), ("kpts", kp), ("pos", pos))}
    measured = link_ball(candidates, fps, height)
    return {"times": times, "fps": fps, "players": tracks, "rackets": rackets,
            "ball_measured": measured, "ball": fill_gaps(measured, times, .25)}


def save_stills(path, wanted):
    """wanted: {frame_index: [(box, output_path), ...]}. Reads in order; seeking is unreliable."""
    cap = open_video(path)
    last = max(wanted, default=-1)
    for i in range(last + 1):
        if not cap.grab():
            break
        if i not in wanted:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        frame = shrink(frame)
        for (x1, y1, x2, y2), out in wanted[i]:
            crop = frame[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
            if crop.size:
                cv2.imwrite(str(out), crop)
    cap.release()
