"""Rules that turn a player's shots and positions into coaching advice."""
from collections import Counter

import numpy as np

from .court import KITCHEN_LINE, depth_zone, ideal_position, lateral_zone, to_own

PLACE = {"kitchen": "at their kitchen line", "transition": "in the middle of their court",
         "baseline": "back at their baseline"}
LATERAL = {"left": "your left", "middle": "the middle", "right": "your right"}


def build_report(analysis, shots, player):
    side = player.split("_")[0]
    doubles = analysis["doubles"]
    partner = next((p for p in analysis["players"] if p.startswith(side) and p != player), None)
    mine = [s for s in shots if s["player"] == player]
    tips = []

    def tip(area, priority, title, detail, drill, moments=()):
        tips.append({"area": area, "priority": priority, "title": title, "detail": detail, "drill": drill,
                     "moments": [m["t"] for m in moments][:8]})

    stats = _positioning(analysis, shots, player, partner, side, tip)
    _shot_choice(mine, shots, tip)
    responses = _responses(shots, player, partner, side, doubles, tip)
    paddle = _paddle(mine, tip)
    tips.sort(key=lambda t: t["priority"])

    known = [s for s in mine if s["wing"]]
    stats.update(shots=len(mine), forehands=sum(s["wing"] == "forehand" for s in known),
                 backhands=sum(s["wing"] == "backhand" for s in known),
                 rallies=len({s["rally"] for s in shots}))
    notes = []
    if len(mine) < 15:
        notes.append(f"Only {len(mine)} shots were found for this player, so treat this as a first look. "
                     "A full game gives much steadier advice.")
    unsure = sum(s["conf"] < .5 for s in mine)
    if mine and unsure / len(mine) > .4:
        notes.append(f"The ball was hard to see on {unsure} of {len(mine)} shots; those are judged from sound and "
                     "swing only.")
    return {"player": player, "tips": tips, "stats": stats, "responses": responses, "paddle": paddle,
            "types": Counter(s["type"] for s in mine), "shots": mine, "notes": notes}


def _positioning(analysis, shots, player, partner, side, tip):
    """Uses only the time while rallies are being played."""
    times = np.array(analysis["track_times"])
    track = np.array(analysis["players"][player]["track"], dtype=float)
    own = np.array([to_own(p, side) for p in track])
    live = np.zeros(len(times), bool)
    for r in {s["rally"] for s in shots}:
        group = [s for s in shots if s["rally"] == r]
        # From the fourth shot both teams are free to come forward
        settled = [s["t"] for s in group if (s["number"] or 99) >= 4]
        if settled:
            live |= (times >= settled[0]) & (times <= group[-1]["t"])
    live &= ~np.isnan(own[:, 0])
    stats = {"zones": None, "partner_gap": None}
    if live.sum() >= 50:  # five seconds at 10 samples a second
        zones = [depth_zone(y) for y in own[live, 1]]
        share = {z: round(100 * zones.count(z) / len(zones)) for z in ("kitchen", "transition", "baseline")}
        stats["zones"] = share
        if share["transition"] > 30:
            tip("Positioning", 1, "Get out of the middle of the court",
                f"You spent {share['transition']}% of settled rally time between the baseline and the kitchen. "
                "Balls land at your feet there. Move through it: split-step as the opponent hits, then go again.",
                "Transition drill: start at the baseline, hit a drop, take 2-3 steps, split-step, reset the next ball, "
                "and repeat until you reach the kitchen line.")
        if share["kitchen"] < 45:
            tip("Positioning", 1, "Reach the kitchen line sooner",
                f"You were at the kitchen line for {share['kitchen']}% of settled rally time. The team at the line can "
                "hit down and take time away, so that is where you want to finish every point.",
                "Play games to 7 where a rally only counts if you were at the kitchen line when it ended.")
        elif share["kitchen"] >= 65:
            tip("Positioning", 3, "Good kitchen line presence",
                f"You held the line for {share['kitchen']}% of settled rally time. Keep that up.", "")
    if partner:
        other = np.array([to_own(p, side) for p in np.array(analysis["players"][partner]["track"], dtype=float)])
        both = live & ~np.isnan(other[:, 0])
        if both.sum() >= 50:
            gap = np.abs(own[both, 0] - other[both, 0])
            split = np.abs(own[both, 1] - other[both, 1]) > 6
            stats["partner_gap"] = round(float(np.median(gap)), 1)
            if (gap > 12).mean() > .25:
                tip("Positioning", 1, "Close the gap with your partner",
                    f"You were more than 12 ft apart for {round(100 * (gap > 12).mean())}% of settled play, which leaves "
                    "the middle open. Aim for about 8-10 ft.",
                    "Shadow drill: hold a 9 ft rope between you and slide together as a third person points left or right.")
            if (gap < 4).mean() > .25:
                tip("Positioning", 2, "Spread out from your partner",
                    f"You were within 4 ft of each other for {round(100 * (gap < 4).mean())}% of settled play, leaving the "
                    "sidelines open. Agree who takes the middle ball so you can both hold your half.",
                    "Call \"mine\" or \"yours\" on every middle ball for a whole game.")
            if split.mean() > .3:
                tip("Positioning", 1, "Move up and back as a pair",
                    f"One of you was up while the other was back for {round(100 * split.mean())}% of settled play. That opens a "
                    "diagonal lane between you.",
                    "After each drop, say \"go\" or \"stay\" so you both move together.")
    return stats


def _shot_choice(mine, shots, tip):
    def of(*types):
        return [s for s in mine if s["type"] in types]

    thirds = [s for s in mine if s["number"] == 3 and s["type"] in ("drop", "drive")]
    drives = [s for s in thirds if s["type"] == "drive"]
    if len(thirds) >= 4 and len(drives) / len(thirds) > .7:
        tip("Shot choice", 1, "Mix in more third-shot drops",
            f"{len(drives)} of your {len(thirds)} third shots were drives. Opponents waiting at the net can block those "
            "back at your feet; a drop gives you time to come forward.",
            "From the baseline, hit 20 drops that would bounce in the kitchen. Move back one step only after 7 in 10 land.",
            drives)
    low = [s for s in of("speed-up") if s["height"] is not None and s["height"] < .4]
    if len(low) >= 2:
        tip("Shot choice", 1, "Don't speed up low balls",
            f"You attacked {len(low)} balls from below about waist height near the net. Those have to travel upwards, so "
            "they sit up for a counter-attack. Dink them and wait for one above net height.",
            "Dink rally where either player may attack only when the ball is above the net tape.", low)
    after = {s["id"]: s for s in shots}
    popped = [s for s in of("dink", "drop") if not s["last"] and after[s["id"] + 1]["type"] == "overhead"]
    if len(popped) >= 2:
        tip("Shot choice", 1, "Keep soft shots lower",
            f"{len(popped)} of your dinks or drops were answered with an overhead, so they floated too high. Loosen your "
            "grip and lift from the shoulder instead of flicking the wrist.",
            "Dink with a partner under a string tied 1 ft above the net.", popped)
    returns = [s for s in of("return") if s["reply_y"] is not None]
    short = [s for s in returns if s["reply_y"] > 6]
    if len(returns) >= 3 and len(short) / len(returns) > .5:
        tip("Shot choice", 2, "Hit deeper returns",
            f"{len(short)} of {len(returns)} returns were played from well inside the baseline. A deep return "
            "keeps the serving team back and gives you time to reach the kitchen.",
            "Lay a towel 4 ft inside the baseline and aim 20 returns past it, high over the net.", short)
    serves = [s for s in of("serve") if s["reply_y"] is not None]
    shallow = [s for s in serves if s["reply_y"] > 5]
    if len(serves) >= 3 and len(shallow) / len(serves) > .5:
        tip("Shot choice", 2, "Serve deeper",
            f"{len(shallow)} of {len(serves)} serves let the returner step inside the baseline.",
            "Hit 20 serves aiming for the last 4 ft of the box; use more height, not more power.", shallow)
    moving = [s for s in mine if s["moving"] is not None and s["moving"] > 7 and s["type"] != "serve"]
    if len(mine) >= 8 and len(moving) / len(mine) > .3:
        tip("Shot choice", 2, "Be still when you hit",
            f"You were still running on {len(moving)} of {len(mine)} shots. Stop a step early, even if you are not all the way "
            "to the line; balance matters more than two extra feet.",
            "Call \"set\" out loud before each opponent contact and freeze your feet as you say it.", moving)
    wings = Counter(s["wing"] for s in mine if s["wing"])
    if sum(wings.values()) >= 12:
        weak, count = min((("backhand", wings["backhand"]), ("forehand", wings["forehand"])), key=lambda w: w[1])
        if count / sum(wings.values()) < .15:
            tip("Shot choice", 3, f"Use your {weak} more",
                f"Only {count} of {sum(wings.values())} shots were {weak}s. If you run around that side you "
                "leave court open behind you.", f"Dink {weak}-only for five minutes at the start of each session.")
    ends = [s for s in mine if s["last"]]
    if len(ends) >= 4:
        kinds = Counter(s["type"] for s in ends if s["type"] != "other").most_common(1)
        most = f" The most common was the {kinds[0][0]}." if kinds else ""
        tip("Shot choice", 3, "Watch how your points ended",
            f"{len(ends)} rallies ended on your shot.{most} The video can't say whether each was a winner or a miss, so "
            "watch these moments and look for a pattern.", "", ends)


def _responses(shots, player, partner, side, doubles, tip):
    """For each place the opponents hit from: where this player was, and where to be."""
    groups, crept = {}, []
    for n, s in enumerate(shots):
        if s["player"].startswith(side) or player not in s["everyone"]:
            continue
        me = to_own(s["everyone"][player], side)
        opp = to_own(s["everyone"][s["player"]], side) if s["player"] in s["everyone"] else (20 - s["x"], 44 - s["y"])
        on_left = True
        if partner and partner in s["everyone"]:
            on_left = me[0] <= to_own(s["everyone"][partner], side)[0]
        elif doubles:
            on_left = me[0] < 10
        serving = s["number"] == 2  # the return is coming, and it must bounce
        receiving_serve = s["number"] == 1
        if receiving_serve:
            continue  # positions before the return are set by the rules
        # In singles, staying back is a fair choice when you are already back there
        stay_back = serving or (not doubles and me[1] < 7)
        want = ideal_position(*opp, doubles=doubles, on_left=on_left, stay_back=stay_back)
        if serving:
            if me[1] > 3:
                crept.append(s)
            continue
        key = (depth_zone(44 - opp[1]), lateral_zone(opp[0]), on_left if doubles else None, stay_back)
        groups.setdefault(key, []).append((s, opp, me, want))
    if len(crept) >= 2:
        tip("Positioning", 1, "Stay back after your team serves",
            f"You were inside the baseline on {len(crept)} returns. The return has to bounce, so a deep one will catch your "
            "feet. Wait behind the baseline until you see where it lands.",
            "Serve, take one step back, and touch the ground behind the baseline before moving forward.", crept)

    out = []
    for (depth, lateral, on_left, stay_back), rows in groups.items():
        opp, me, want = (np.mean([r[k] for r in rows], axis=0) for k in (1, 2, 3))
        dx, dy = want - me
        moves = []
        if abs(dy) >= 2:
            moves.append(f"{abs(dy):.0f} ft {'forward' if dy > 0 else 'back'}")
        if abs(dx) >= 1.5:
            moves.append(f"{abs(dx):.0f} ft to your {'right' if dx > 0 else 'left'}")
        half = "" if on_left is None else f", with you covering the {'left' if on_left else 'right'}"
        out.append({
            "when": f"Opponent hits from {LATERAL[lateral]}, {PLACE[depth]}{half}", "count": len(rows),
            "advice": f"Be {' and '.join(moves)} of where you were." if moves else "You were in a good spot. Keep it.",
            "opponent": np.round(opp, 1).tolist(), "actual": np.round(me, 1).tolist(),
            "ideal": np.round(want, 1).tolist(), "off_by": round(float(np.hypot(dx, dy)), 1),
            "moments": [r[0]["t"] for r in rows][:8]})
    out.sort(key=lambda r: -r["count"] * r["off_by"])
    big = [r for r in out if r["count"] >= 3 and r["off_by"] >= 4]
    if big:
        tip("Where to go", 1, "Your biggest gap when opponents hit",
            f"{big[0]['when']} ({big[0]['count']} times): {big[0]['advice'][0].lower() + big[0]['advice'][1:]}",
            "Have a partner feed from that spot while you recover to the marked position before each ball.",
            [{"t": t} for t in big[0]["moments"]])
    return out


def _paddle(mine, tip):
    read = [s for s in mine if s["paddle"]]
    zones = Counter(s["paddle_zone"] for s in read)
    if len(read) >= 5:
        off = {z: c for z, c in zones.items() if z != "sweet spot"}
        worst = max(off, key=off.get) if off else None
        if worst and off[worst] / len(read) > .3:
            why = {"tip": ("You are reaching. Move your feet so contact is closer to your body.",
                           "Dink while keeping your elbow a hand's width from your ribs."),
                   "throat": ("The ball is getting too close to your hand. Meet it further in front and give yourself room.",
                              "Drop-feed 20 balls and hit each one at arm's length in front of your lead foot."),
                   "edge": ("The paddle face is off line with the ball. Shorten the backswing and watch the ball onto the paddle.",
                            "Tap the ball upwards 50 times, looking only for centre contact.")}[worst]
            tip("Paddle contact", 1 if off[worst] / len(read) > .5 else 2, f"Too many hits off the {worst}",
                f"{off[worst]} of {len(read)} readable contacts were on the {worst}. {why[0]}", why[1],
                [s for s in read if s["paddle_zone"] == worst])
        elif zones["sweet spot"] / len(read) >= .7:
            tip("Paddle contact", 3, "Clean contact",
                f"{zones['sweet spot']} of {len(read)} readable contacts were on the sweet spot.", "")
    return {"read": len(read), "total": len(mine), "zones": zones,
            "points": [{**s["paddle"], "id": s["id"], "zone": s["paddle_zone"]} for s in read]}
