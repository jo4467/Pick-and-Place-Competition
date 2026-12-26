import math

import numpy as np

import fastkin

BARRIER_Z = 0.200          # m, world and base frame
DEFAULT_MARGIN = 0.010     # m, FP-21 acceptance criterion
LINK_RADIUS = 0.060        # m, conservative padding around joint centres 3..7

# Gripper geometry in the end-effector (TCP) frame of calculateFK.
# z points from the hand towards the fingertips; the fingers slide along y.
FINGER_HALF_X = 0.011      # half the pad width (along x)
FINGER_THICK = 0.014       # finger thickness outward from the inner face (along y)
FINGER_Z = (-0.045, 0.0085)  # finger base (hand face) to fingertip
HAND_HALF_X = 0.031
HAND_HALF_Y = 0.1025
HAND_Z = (-0.1034, -0.045)   # flange to the bottom face of the hand


def within_limits(q):
    q = np.asarray(q, dtype=float)
    return bool(np.all(q >= fastkin.Q_LOWER) and np.all(q <= fastkin.Q_UPPER))


def finger_boxes(width):
    w2 = 0.5 * width
    boxes = []
    for sign in (1.0, -1.0):
        y0, y1 = sign * w2, sign * (w2 + FINGER_THICK)
        boxes.append((np.array([-FINGER_HALF_X, min(y0, y1), FINGER_Z[0]]),
                      np.array([FINGER_HALF_X, max(y0, y1), FINGER_Z[1]])))
    return boxes


def hand_box():
    return (np.array([-HAND_HALF_X, -HAND_HALF_Y, HAND_Z[0]]),
            np.array([HAND_HALF_X, HAND_HALF_Y, HAND_Z[1]]))


def _box_corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0])
                     for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def gripper_points(T0e, width=0.08):
    pts = [_box_corners(lo, hi) for lo, hi in finger_boxes(width)]
    pts.append(_box_corners(*hand_box()))
    P = np.vstack(pts)
    return P @ T0e[:3, :3].T + T0e[:3, 3]


def lowest_point(q, width=0.08):
    Ts = fastkin.frames(np.asarray(q, dtype=float))
    joints, T0e = fastkin.joint_positions(Ts), Ts[7]
    z_links = float(np.min(joints[2:7, 2])) - LINK_RADIUS
    z_grip = float(np.min(gripper_points(T0e, width)[:, 2]))
    return min(z_links, z_grip)


def is_safe(q, margin=DEFAULT_MARGIN, width=0.08):
    if not within_limits(q):
        return False
    return lowest_point(q, width) >= BARRIER_Z + margin


def segment_safe(q1, q2, margin=DEFAULT_MARGIN, width=0.08, step=0.05):
    q1 = np.asarray(q1, dtype=float)
    q2 = np.asarray(q2, dtype=float)
    n = max(1, int(math.ceil(np.max(np.abs(q2 - q1)) / step)))
    for s in np.linspace(0.0, 1.0, n + 1):
        if not is_safe(q1 + s * (q2 - q1), margin, width):
            return False
    return True
