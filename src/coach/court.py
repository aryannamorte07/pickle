"""Court geometry. All distances are in feet.

Global frame: origin at the near-left corner as seen by the camera, x to the
right, y away from the camera, net at y=22.
Own frame: the same court from one player's point of view. Their baseline is
y=0, the net is y=22, and x grows towards their right hand side.
"""
import cv2
import numpy as np

WIDTH, LENGTH, NET, KITCHEN = 20.0, 44.0, 22.0, 7.0
KITCHEN_LINE = NET - KITCHEN  # own-frame y of the kitchen (non-volley) line
READY_AT_KITCHEN = KITCHEN_LINE - 0.5
READY_AT_BASELINE = -1.0

# Click order used by the UI: near-left, near-right, far-right, far-left
CORNERS = np.float32([[0, 0], [WIDTH, 0], [WIDTH, LENGTH], [0, LENGTH]])


class Court:
    def __init__(self, corners_px):
        pts = np.float32(corners_px)
        if pts.shape != (4, 2) or not np.isfinite(pts).all():
            raise ValueError("Four court corners are needed.")
        hull = cv2.convexHull(pts)
        if len(hull) != 4 or not cv2.isContourConvex(pts.reshape(-1, 1, 2)):
            raise ValueError("Those corners don't form a court shape. Click them in the order shown.")
        if pts[:2, 1].mean() <= pts[2:, 1].mean() or pts[0, 0] >= pts[1, 0] or pts[3, 0] >= pts[2, 0]:
            raise ValueError("Corners are out of order: near-left, near-right, far-right, far-left.")
        self.to_court = cv2.getPerspectiveTransform(pts, CORNERS)
        self.to_image = cv2.getPerspectiveTransform(CORNERS, pts)

    def project(self, points_px):
        p = np.float32(points_px).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.to_court).reshape(-1, 2)

    def unproject(self, points_ft):
        p = np.float32(points_ft).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(p, self.to_image).reshape(-1, 2)

    def px_per_foot(self, y):
        a, b = self.unproject([[0, y], [WIDTH, y]])
        return float(np.linalg.norm(b - a)) / WIDTH

    def guide_lines(self):
        """Lines the user can compare with the painted ones."""
        lines = [
            ([0, 0], [WIDTH, 0]), ([WIDTH, 0], [WIDTH, LENGTH]),
            ([WIDTH, LENGTH], [0, LENGTH]), ([0, LENGTH], [0, 0]),
            ([0, NET - KITCHEN], [WIDTH, NET - KITCHEN]),
            ([0, NET + KITCHEN], [WIDTH, NET + KITCHEN]),
            ([10, 0], [10, NET - KITCHEN]), ([10, NET + KITCHEN], [10, LENGTH]),
        ]
        return [self.unproject(l).tolist() for l in lines]


def to_own(pos, side):
    x, y = pos
    return (x, y) if side == "near" else (WIDTH - x, LENGTH - y)


def depth_zone(own_y):
    if own_y >= KITCHEN_LINE - 3:
        return "kitchen"
    return "transition" if own_y >= 5 else "baseline"


def lateral_zone(own_x):
    return "left" if own_x < WIDTH / 3 else "right" if own_x > 2 * WIDTH / 3 else "middle"


def ideal_position(opp_x, opp_y, doubles, on_left=True, stay_back=False):
    """Where to be when an opponent makes contact, in the player's own frame.

    (opp_x, opp_y) is the opponent in the same frame, so opp_y > 22.
    The idea is to split the angle the opponent can hit into: one player
    stands on the middle of it, two partners take a half each.
    """
    y = READY_AT_BASELINE if stay_back else READY_AT_KITCHEN
    target_y = max(y, 0) / 2
    left = np.arctan2(0 - opp_x, opp_y - target_y)
    right = np.arctan2(WIDTH - opp_x, opp_y - target_y)
    share = (0.25 if on_left else 0.75) if doubles else 0.5
    x = opp_x + np.tan(left + share * (right - left)) * (opp_y - y)
    return float(np.clip(x, 1, WIDTH - 1)), float(y)
