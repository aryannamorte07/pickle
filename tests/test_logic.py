import numpy as np
import pytest

from coach.court import Court, ideal_position, to_own
from coach.feedback import build_report
from coach.shots import classify, describe, find_hits, paddle_contact, paddle_zone
from coach.vision import link_ball

PX = [[200, 1000], [1700, 1000], [1250, 400], [650, 400]]


def test_court_round_trip_and_bad_corners():
    c = Court(PX)
    assert np.allclose(c.project(c.unproject([[5, 30]])), [[5, 30]], atol=.01)
    with pytest.raises(ValueError):
        Court([PX[2], PX[3], PX[0], PX[1]])
    with pytest.raises(ValueError):
        Court([PX[0]] * 4)


def test_own_frame_mirrors_far_side():
    assert to_own((3, 40), "far") == (17, 4)


def test_ideal_position_is_balanced_and_follows_the_ball():
    assert ideal_position(10, 44, False)[0] == pytest.approx(10)
    left, right = (ideal_position(10, 44, True, on_left=s)[0] for s in (True, False))
    assert left + right == pytest.approx(20)
    assert 6 < right - left < 11
    assert ideal_position(18, 30, False)[0] > 10 > ideal_position(2, 30, False)[0]
    assert ideal_position(10, 44, True, stay_back=True)[1] < 0


def test_ball_path_ignores_noise_and_static_ball():
    rng = np.random.default_rng(0)
    truth = [(100 + 12 * i, 300 + 5 * i) for i in range(90)]
    cands = [[(x, y, .4), (900., 900., .9)] + [(*rng.uniform(0, 1000, 2), .1)] for x, y in truth]
    path = link_ball(cands, 30, 1080)
    assert (np.linalg.norm(path - truth, axis=1) < 1).mean() > .95


def rally_data(fps=60):
    """Near and far player trading shots, contact at 1s, 2s, 3s."""
    n = 4 * fps
    t = np.arange(n) / fps
    def person(cx, foot, h, pos):
        kp = np.zeros((n, 17, 3)); kp[:, :, 2] = 1
        kp[:, :, :2] = [cx, foot - h / 2]
        kp[:, 5, :2], kp[:, 6, :2] = [cx - .15 * h, foot - .8 * h], [cx + .15 * h, foot - .8 * h]
        kp[:, 9, :2], kp[:, 10, :2] = [cx - .3 * h, foot - .5 * h], [cx + .3 * h, foot - .5 * h]
        return {"box": np.tile([cx - .2 * h, foot - h, cx + .2 * h, foot], (n, 1)).astype(float), "kpts": kp,
                "pos": np.tile(pos, (n, 1)).astype(float)}
    near, far = person(900, 1000, 330, (10, 0)), person(900, 450, 130, (10, 44))
    a, b = near["kpts"][0, 10, :2] + [40, 0], far["kpts"][0, 10, :2] + [15, 0]
    w = np.abs((t % 2) - 1)[:, None]  # 0 at the near player on odd seconds
    ball = a * (1 - w) + b * w
    return {"times": t, "fps": fps, "ball": ball, "ball_measured": ball.copy(), "rackets": [[] for _ in t],
            "players": {"near_1": near, "far_1": far}}


def test_hits_are_found_and_named():
    d = rally_data()
    hits = find_hits(d, np.array([1.0, 1.5, 2.0, 3.0]))  # 1.5 is a bounce
    assert [h["player"] for h in hits] == ["near_1", "far_1", "near_1"]
    assert [h["frame"] / 60 for h in hits] == pytest.approx([1, 2, 3], abs=.05)
    s = classify(describe(d, hits))
    assert [x["type"] for x in s[:2]] == ["serve", "return"]
    assert s[0]["wing"] == "forehand"
    assert s[0]["speed"] == pytest.approx(30, abs=2)  # 44 ft in one second


def test_silent_hits_dropped_only_when_sound_is_reliable():
    d = rally_data()
    assert len(find_hits(d, np.array([]))) == 3  # no sound: keep what was seen
    assert len(find_hits(d, np.array([1.0, 2.0]))) == 3  # a third went unheard: sound can't rule hits out
    # A tracking slip: the ball jumps back to the near player's hand at 2.5s, without a sound
    fps, hand = 60, d["players"]["near_1"]["kpts"][0, 10, :2]
    d["ball"][148:153] = hand
    pops = np.array([1.0, 2.0, 3.0])
    assert [round(h["frame"] / fps) for h in find_hits(d, pops)] == [1, 2, 3]
    assert any(140 < h["frame"] < 160 for h in find_hits(d, np.array([])))


def test_paddle_contact_reads_offset_and_refuses_fast_ball():
    d = rally_data()
    wrist, scale = d["players"]["near_1"]["kpts"][60, 10, :2], 330 / 66
    # Paddle pointing straight up from the hand, with its tip 13 inches above the wrist
    for f in range(50, 70):
        d["rackets"][f] = [[wrist[0] - 4 * scale, wrist[1] - 13 * scale, wrist[0] + 4 * scale, wrist[1] - 2 * scale]]
    ball = np.tile(wrist + np.array([0, -11.5 * scale]), (240, 1))
    d["ball_measured"] = ball + np.arange(-60, 180)[:, None] * [3, 0]
    hit = {"frame": 60, "player": "near_1", "ball_seen": True}
    c = paddle_contact(d, hit)
    assert c["along"] == pytest.approx(4, abs=.2) and paddle_zone(c) == "tip"
    d["ball_measured"] = ball + np.arange(-60, 180)[:, None] * [80, 0]
    assert paddle_contact(d, hit) is None


def fake_match(my_y=8.0):
    shots, t = [], 0.0
    pos = {"near_1": [5, my_y], "near_2": [15, 14.5], "far_1": [5, 30], "far_2": [15, 30]}
    for _ in range(4):
        t += 6
        for k in range(8):
            p = ("near_1", "far_1", "near_2", "far_2")[k % 4]
            shots.append({"t": t, "player": p, "conf": .9, "x": 5, "y": 0 if k < 2 else 12, "height": .5, "arm": "right",
                          "across_body": "right", "paddle": {"along": 4.5, "across": 0, "error": 1, "source": "video"},
                          "moving": 1, "everyone": pos})
            t += 1
    grid = np.arange(0, t, .1)
    return {"doubles": True, "shots": shots, "track_times": grid.tolist(),
            "players": {p: {"track": [xy] * len(grid)} for p, xy in pos.items()}}


def test_report_flags_known_problems_and_corrections_apply():
    a = fake_match()
    titles = [t["title"] for t in build_report(a, classify(a["shots"]), "near_1")["tips"]]
    assert "Get out of the middle of the court" in titles
    assert "Too many hits off the tip" in titles
    assert "Stay back after your team serves" in titles
    fixed = classify(a["shots"], {"4": {"type": "lob", "paddle": {"along": 0, "across": 0}}})
    assert fixed[4]["type"] == "lob" and fixed[4]["paddle_zone"] == "sweet spot"
    good = build_report(a, classify(a["shots"]), "near_2")
    assert "Good kitchen line presence" in [t["title"] for t in good["tips"]]


def test_missing_tracks_do_not_crash():
    a = fake_match()
    a["players"]["near_1"]["track"] = [[None, None]] * len(a["track_times"])
    assert build_report(a, classify(a["shots"]), "near_1")["stats"]["zones"] is None
    assert build_report(a, [], "far_1")["tips"] == []
