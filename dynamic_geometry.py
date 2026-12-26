"""
Turntable geometry for the dynamic blocks, all in the robot base frame.

The handout puts each base 0.990 m from the world origin along world y, so the
turntable centre is at (0, +0.990) for red and (0, -0.990) for blue. The TAs
place the table by hand: simple_tracker.py measures its centre and height from
the blocks riding it and sets them here. Until then the handout ones are used.
"""
import collections
import math

import numpy as np

import barrier
import fastkin

TABLE_Y = 0.990            # m, base to world origin along world y
SURFACE_Z = 0.200          # m, handout table height
TURNTABLE_RADIUS = 0.305   # m
CUBE_EDGE = 0.0508         # m (sim blocks are 2 in; the handout says 50 mm)
CENTER_MAX_OFFSET = 0.20   # m, a measured centre further than this from the handout one is refused
SURFACE_WINDOW = (-0.075, 0.045)   # m about SURFACE_Z, where a measured height is believed

Block = collections.namedtuple("Block", "name is_dynamic is_rect T_base t")

_FITTED = {}               # team -> measured centre (x, y)
_SURFACE = {}              # team -> measured surface z


def team_sign(team):
    if team not in ("red", "blue"):
        raise ValueError("team must be 'red' or 'blue', got %r" % (team,))
    return 1.0 if team == "red" else -1.0


def handout_center(team):
    return np.array([0.0, team_sign(team) * TABLE_Y, SURFACE_Z])


def turntable_center(team):
    c = handout_center(team)
    if team in _FITTED:
        c[:2] = _FITTED[team]
    c[2] = surface_z(team)
    return c


def surface_z(team):
    return _SURFACE.get(team, SURFACE_Z)


def block_center_z(team):
    return surface_z(team) + CUBE_EDGE / 2.0


def set_surface_z(team, z):
    if not SURFACE_Z + SURFACE_WINDOW[0] <= z <= SURFACE_Z + SURFACE_WINDOW[1]:
        return False
    _SURFACE[team] = float(z)
    return True


def surface_is_measured(team):
    return team in _SURFACE


def set_turntable_center(team, xy):
    xy = np.array(xy, dtype=float)[:2]
    if np.linalg.norm(xy - handout_center(team)[:2]) > CENTER_MAX_OFFSET:
        return False
    _FITTED[team] = xy
    return True


def center_is_fitted(team):
    return team in _FITTED


def reset_turntable_center(team):
    _FITTED.pop(team, None)
    _SURFACE.pop(team, None)


def table_gate(team):
    # blocks further than this from the centre are not on the table (wider until it is found)
    return TURNTABLE_RADIUS + 0.03 + (0.0 if team in _FITTED else CENTER_MAX_OFFSET)


def near_angle(team):
    # angle about the table centre of the point nearest the base
    c = turntable_center(team)
    return math.atan2(-c[1], -c[0])


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def top_down_R(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def top_down_pose(p, yaw):
    T = np.eye(4)
    T[:3, :3] = top_down_R(yaw)
    T[:3, 3] = p
    return T


def ee_yaw(R):
    return math.atan2(R[1, 0], R[0, 0])


def polar(p, team):
    c = turntable_center(team)
    dx, dy = float(p[0] - c[0]), float(p[1] - c[1])
    return math.hypot(dx, dy), math.atan2(dy, dx)


def from_polar(r, th, team, z):
    c = turntable_center(team)
    return np.array([c[0] + r * math.cos(th), c[1] + r * math.sin(th), z])


def grasp_yaws(T_block, is_rect):
    # hand yaws that grip across a pair of faces: 4 for a cube, 2 for a rect (hand x along
    # its long axis, local x in double_cube.xacro, which is its first horizontal axis)
    R = np.asarray(T_block)[:3, :3]
    side = 1 if int(np.argmax(np.abs(R[2, :]))) == 0 else 0
    base = math.atan2(R[1, side], R[0, side])
    # TODO (Ed #229): uncomment if auditorium hardware rect poses are rotated 90 deg about Z
    # (Robot 4 on 12/11 did NOT need this; hardware-only toggle — also check grasping.py)
    # if is_rect:
    #     base += math.pi / 2.0
    n = 2 if is_rect else 4
    return [wrap(base + k * 2.0 * math.pi / n) for k in range(n)]


def radial_misalignment(yaw, p, team):
    # angle between the closing axis (hand y) and the table radius at p, 0 to pi/2
    d = abs(wrap(yaw - math.pi / 2.0 - polar(p, team)[1]))
    return min(d, math.pi - d)


def nearest_equivalent_yaw(yaw, ref, is_rect):
    step = math.pi if is_rect else math.pi / 2.0
    return yaw + round((ref - yaw) / step) * step


# (hand z, furthest reach from the base axis with a top-down IK solution for most yaws)
REACH_TABLE = ((0.22, 0.802), (0.25, 0.797), (0.28, 0.791), (0.31, 0.783),
               (0.34, 0.774), (0.37, 0.765), (0.40, 0.752), (0.45, 0.730))


def reach_radius(z):
    return float(np.interp(z, [r[0] for r in REACH_TABLE], [r[1] for r in REACH_TABLE]))


def solve_pose(T, seeds):
    # IK from each seed in turn: the first solution 3 cm inside the joint limits that clears the barrier
    for seed in seeds:
        if seed is not None:
            q, ok = fastkin.ik(T, seed, limit_pad=0.03)
            if ok and barrier.is_safe(q):
                return q
    return None


def diff_ik_step(q, x_des, R_des, v_ff, w_ff, kp, kr, qd_max, k_center=0.2, lam=0.03):
    # one resolved-rate step: joint speeds toward (x_des, R_des) plus the feed-forward
    # velocity, the null space pulling the joints toward the middle of their range
    Ts = fastkin.frames(q)
    e = np.asarray(x_des, dtype=float) - Ts[7][:3, 3]
    er = fastkin.rot_error(np.asarray(R_des, dtype=float), Ts[7][:3, :3])
    xi = np.concatenate([np.asarray(v_ff, dtype=float) + kp * e, np.asarray(w_ff, dtype=float) + kr * er])
    J = fastkin.jacobian(Ts)
    J_pinv = J.T @ np.linalg.inv(J @ J.T + (lam * lam) * np.eye(6))
    dq_center = -k_center * 2.0 * (q - fastkin.Q_CENTER) / (fastkin.Q_UPPER - fastkin.Q_LOWER)
    dq = J_pinv @ xi + (np.eye(7) - J_pinv @ J) @ dq_center
    m = float(np.max(np.abs(dq)))
    if m > qd_max:
        dq *= qd_max / m
    return dq, float(np.linalg.norm(e))
