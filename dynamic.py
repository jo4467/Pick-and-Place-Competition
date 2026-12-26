"""
Catching blocks on the turntable.

    grabber = DynamicGrabber(arm, detector, team)
    ok = grabber.try_pick(tracker, deadline)     # deadline in ROS time

A pick watches from the view pose until the table speed is known, plans the
earliest meeting with a block in reach, moves over it with one
safe_move_to_position, then streams joint commands at 50 Hz to follow it down,
close the gripper and lift. On success the arm stays lifted, holding the block
(grabber.last has its name and is_rect); otherwise the gripper opens and the arm
goes back to the view pose (grabber.last["reason"] says why).

Only the handout's robot commands are used, and every one is checked with barrier.py.
"""
import collections
import math
import threading

import numpy as np
import rospy
from core.utils import time_in_seconds

import barrier
import dynamic_geometry as G
import fastkin
import poses

# safe_move_to_position takes max(|dq| / V_MAX, 0.5) / SPEED_RATIO seconds (franka_interface)
V_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
SPEED_RATIO = 0.15
MIN_TRAJ = 0.5

# heights (m)
GRASP_DZ = 0.004                                   # hand (TCP) above the block centre when gripping
MIN_TCP_Z = barrier.BARRIER_Z + 0.0085 + 0.012     # fingertips 12 mm above the barrier
HOVER_DZ = 0.070                                   # hover above the grasp height
LOW_HOVER_DZ = 0.045                               # for rects and cubes near the table centre
LIFT_DZ = 0.120
HANDOVER_MIN_Z = 0.30                              # a lift that stops lower carries the block to the post pose
SLIDE_DZ = 0.045                                   # while sliding from the camera spot to over the block

# following
LOOP_DT = 0.02                       # s, 50 Hz
KP, KR = 3.0, 2.5                    # 1/s, position and rotation gains
QD_MAX = 0.6                         # rad/s per joint
LEASH = 0.12                         # rad ahead of the measured joints (the arm refuses 0.25)
LEAD = 0.10                          # s, aim this far ahead of the block
DESCEND_SPEED, LIFT_SPEED, SLIDE_SPEED = 0.08, 0.12, 0.10    # m/s
LOCK_TOL = 0.006                     # m, go down once this close
GRASP_TOL = 0.008                    # m, close once this close
PAUSE_ERR = 0.012                    # m, stop going down while further off
SLIDE_LAG = 0.015                    # m, stop sliding while further off
ABORT_ERR = 0.030                    # m, give up
LOCK_TIMEOUT = 3.0                   # s
ATTEMPT_TIMEOUT = 30.0               # s of following
GRIP_TIMEOUT = 6.0                   # s for the gripper to open or close
MIN_SIGHTINGS = 3                    # hover sightings of a cube before going down
# a finger landed on a block: the hand is 12 mm above the command and came down less than 3 mm in 0.3 s
BLOCK_LAG, BLOCK_DROP, BLOCK_TIME = 0.012, 0.003, 0.30

# planning
WATCH_TIME = 1.0                     # s, watch at least this long before planning
MAX_WAIT = 30.0                      # s at the view pose waiting for a block
STILL_SPEED = 0.02                   # rad/s, slower joints: the arm (and camera) stands still
APPROACH_OVERHEAD = 0.7              # s after a move before following starts
FOLLOW_MIN, RECT_FOLLOW_MIN = 3.0, 2.5   # s of following needed after arriving (lock, down, close, lift ~2.5 s)
PLAN_STEP, PLAN_HORIZON = 0.5, 30.0  # s
REACH_MARGIN = 0.004                 # m inside the reach table
RECT_BONUS = 4.0                     # s, a rect wins if met up to 4 s after a cube (scores double)
LOW_HOVER_COST = 5.0                 # s, a normal pick wins if met up to 5 s after a low-hover one

# the TAs place the turntable by hand: the tracker finds it, the view pose is aimed at it
VIEW_SHIFT_MIN = 0.02                # m, re-aim the view pose once the table is found this far off
SEARCH_AFTER, SEARCH_WATCH = 4.0, 15.0   # s: nothing seen this long, look this long from the wide view
HEIGHT_WAIT = 15.0                   # s from the first pick without a measured table height, then grip at the handout one

# measured gripper widths (m): a held block reads about 35 mm on the robot (padded fingers), 51 in Gazebo
HELD_MIN, HELD_MAX, OPEN_WIDTH = 0.020, 0.060, 0.074

Plan = collections.namedtuple("Plan", "name is_rect t_meet t_start yaw q_meet low yaw_rel look")


def move_duration(q0, q1):
    return max(MIN_TRAJ, float(np.max(np.abs(np.asarray(q1) - np.asarray(q0)) / V_MAX))) / SPEED_RATIO


class Seen(G.Block):
    pass                                 # a Block that also keeps its raw detection (H_cam)


def observe(arm, detector, t, H_ee_cam):
    T_base_cam = fastkin.fk(np.asarray(arm.get_positions(), dtype=float)) @ H_ee_cam
    out = []
    for name, H in detector.get_detections():
        H = np.array(H, dtype=float)
        b = Seen(name, "dynamic" in name, name.startswith("rect"), T_base_cam @ H, t)
        b.H_cam = H
        out.append(b)
    return out


class DynamicGrabber(object):

    def __init__(self, arm, detector, team):
        self.arm = arm
        self.detector = detector
        self.team = team
        self.H_ee_cam = np.asarray(detector.get_H_ee_camera(), dtype=float)
        self.view_q = poses.turntable_view(team)
        self.hover_seed = poses.turntable_hover_seed(team)
        self._aimed = np.zeros(3)        # table found minus handout, that view_q is aimed at
        self._searched = False           # the wide-view search runs once per run
        self.last = {}                   # the last pick: name, is_rect, reason
        self._t0 = 0.0
        self._t_first = None             # start of the first pick
        self._last_meet_q = None
        self._grip_thread = None
        self._rect_cache = {}
        self._raw, self._raw_t = {}, -1e9    # last raw detections, see _fresh
        self._prev_obs = None            # (t, q) at the last look
        self._hover_saw = False          # the hover camera has seen a target
        self._hover_blind = 0            # picks given up because it saw nothing

    @property
    def center(self):
        return G.turntable_center(self.team)

    @property
    def grasp_z(self):
        return max(G.block_center_z(self.team) + GRASP_DZ, MIN_TCP_Z)

    def try_pick(self, tracker, deadline):
        self.last = {"name": None, "is_rect": False, "reason": None}
        self._t0 = time_in_seconds()
        if self._t_first is None:
            self._t_first = self._t0
        try:
            if self._attempt(tracker, deadline):
                return True
        except Exception as exc:         # never leave the arm stuck mid-pick
            self.last["reason"] = "error: %r" % (exc,)
        self._recover()
        return False

    def _attempt(self, tracker, deadline):
        self._aim_view()
        if not self._go_view():
            self.last["reason"] = "cannot reach the view pose"
            return False
        self.open_gripper(wait=False)
        t_view = time_in_seconds()
        t_wait = self._t0

        # watch until the table speed is known; a tracker that saw blocks in the
        # last 0.5 s (the previous pick) skips the first second
        self._observe_into(tracker)
        warm = self._omega_ready(tracker) and self._recently_seen(tracker, 0.5)
        t_next_plan = time_in_seconds() + (0.0 if warm else WATCH_TIME)
        while True:
            self._observe_into(tracker)
            now = time_in_seconds()
            if (not self._searched and not G.center_is_fitted(self.team) and not tracker.names()
                    and now - t_view >= SEARCH_AFTER and deadline - now > SEARCH_WATCH + 15.0):
                self._search(tracker)
                t_next_plan = t_wait = time_in_seconds()
                continue
            if now >= t_next_plan and self._omega_ready(tracker) and self._height_ready():
                plan = self._plan(tracker, now, deadline)
                t_next_plan = time_in_seconds() + 0.5
                if plan is not None:
                    wait = plan.t_start - time_in_seconds()
                    if wait <= 2.0:
                        self._wait_until(plan.t_start, tracker)
                        if wait > 0.5:       # newer sightings: redo the IK for the meeting
                            plan = self._finalise_plan(tracker, plan.name, plan.is_rect, plan.t_meet,
                                                       plan.t_meet + 2.0, self._q(), plan.low, plan.yaw_rel)
                        if plan is not None:
                            break
                    elif now <= deadline - 5.0:   # plan again closer to the time
                        self._wait_until(min(plan.t_start - 2.0, now + 5.0), tracker)
                        continue
            if now > deadline - 5.0 or now - t_wait > MAX_WAIT:
                self.last["reason"] = "no reachable block"
                return False
            rospy.sleep(0.05)

        self.last.update(name=plan.name, is_rect=plan.is_rect)
        if not barrier.segment_safe(self._q(), plan.q_meet):
            self.last["reason"] = "approach path crosses the barrier"
            return False
        self._wait_until(plan.t_start, tracker)
        if not self._move(plan.q_meet):
            self.last["reason"] = "approach move failed"
            return False
        return self._follow(tracker, plan, deadline)

    # ------------------------------------------------------------ finding the table
    def _aim_view(self):
        # move the handout view pose and hover seed by where the table was found, same hand
        # orientation, so the camera sees the same part of the table
        shift = self.center - G.handout_center(self.team)
        if np.linalg.norm(shift - self._aimed) <= VIEW_SHIFT_MIN:
            return
        q0 = poses.turntable_view(self.team)
        q = self._shifted(q0, shift)
        if q is None or not barrier.segment_safe(q0, q):
            return
        self.view_q, self._aimed = q, shift
        seed = self._shifted(poses.turntable_hover_seed(self.team), shift)
        if seed is not None:
            self.hover_seed = seed

    def _shifted(self, q, shift):
        T = fastkin.fk(q)
        T[:3, 3] += shift
        return G.solve_pose(T, [q])

    def _go_view(self):
        q = self._q()
        if np.max(np.abs(q - self.view_q)) <= 0.05:
            return True
        q0 = poses.turntable_view(self.team)
        if not barrier.segment_safe(q, self.view_q) and barrier.segment_safe(q, q0):
            self._move(q0)               # via the handout view pose
        return self._move(self.view_q)

    def _search(self, tracker):
        # no block seen riding the table: watch from the wide view until the table is found
        self._searched = True
        q_wide = poses.Poses(self.team).get_preset("view_turntable_wide")
        if not barrier.segment_safe(self._q(), q_wide):
            return
        if self._move(q_wide):
            t_end = time_in_seconds() + SEARCH_WATCH
            while time_in_seconds() < t_end and not G.center_is_fitted(self.team):
                self._observe_into(tracker)
                rospy.sleep(0.05)
        self._aim_view()
        q = self._q()
        if barrier.segment_safe(q, poses.turntable_view(self.team)) or barrier.segment_safe(q, self.view_q):
            self._go_view()

    # ------------------------------------------------------------ planning
    def _omega_ready(self, tracker):
        if tracker.omega is None or tracker.omega_span < 0.8:
            return False
        std = tracker.omega_std
        return std is None or std <= 0.0025 or time_in_seconds() - self._t0 >= 3.0

    def _height_ready(self):
        # a grip at the wrong height holds the block off the 4 mm place_block expects
        return G.surface_is_measured(self.team) or time_in_seconds() - self._t_first >= HEIGHT_WAIT

    def _recently_seen(self, tracker, age):
        now = time_in_seconds()
        return any(now - tracker.last_seen(n) <= age for n in tracker.names())

    def _reachable(self, p, z):
        return math.hypot(p[0], p[1]) <= G.reach_radius(z) - REACH_MARGIN

    def _look_shift(self, R):
        return R[:2, :2] @ self.H_ee_cam[:2, 3]

    def _tag_in_view(self, T_ee, T_block):
        # would the robots' narrowest lens see the whole top tag from here?
        c = T_block[:3, 3] + np.array([0.0, 0.0, G.CUBE_EDGE / 2.0])
        Ti = np.linalg.inv(T_ee @ self.H_ee_cam)
        x, y, z = Ti[:3, :3] @ c + Ti[:3, 3]
        h = 0.027                        # half the tag diagonal, so any yaw fits
        return z > 0.0 and abs(x) + h < z * 385.0 / 630.0 and abs(y) + h < z * 203.0 / 630.0

    def _choose_yaw(self, T_block, is_rect, seed_q, look=False):
        # cost: move time + 1 s per rad the closing axis is off the radius + 5 s if joint 7
        # ends near its limit. look: arrive with the camera over the block (the hand must
        # reach over it too, it slides there)
        p = T_block[:3, 3]
        best = None
        for yaw in G.grasp_yaws(T_block, is_rect):
            T = G.top_down_pose([p[0], p[1], self.grasp_z + HOVER_DZ], yaw)
            q = self._solve_near(T, seed_q)
            if q is not None and look:
                T[:2, 3] -= self._look_shift(T[:3, :3])
                q = self._solve_near(T, seed_q)
            if q is None:
                continue
            margin7 = min(q[6] - fastkin.Q_LOWER[6], fastkin.Q_UPPER[6] - q[6])
            cost = move_duration(seed_q, q) + G.radial_misalignment(yaw, p, self.team) + (0.0 if margin7 > 0.5 else 5.0)
            if best is None or cost < best[0] - 1e-6:
                best = (cost, yaw, q)
        return best

    def _rect_window(self, name, r, rel):
        # angles about the table, from the point nearest the base, where a low top-down grasp
        # at yaw th + rel (or + pi) has IK at hover and grasp height: (d_lo, d_hi, yaw_rel)
        key = (name, round(r, 3), round(G.wrap(2.0 * rel), 1), tuple(np.round(self.center[:2], 2)),
               round(self.grasp_z, 3))
        if key in self._rect_cache:
            return self._rect_cache[key]
        step, n_side = math.radians(2.5), 12
        near = G.near_angle(self.team)

        def ok_at(d, seed, yaw_rel):
            th = near + d
            q_h = G.solve_pose(G.top_down_pose(G.from_polar(r, th, self.team, self.grasp_z + LOW_HOVER_DZ),
                                               th + yaw_rel), [seed, self.hover_seed])
            if q_h is None:
                return None
            q_g = G.solve_pose(G.top_down_pose(G.from_polar(r, th, self.team, self.grasp_z), th + yaw_rel), [q_h])
            return q_h if q_g is not None else None

        best = None                      # (steps, d_lo, d_hi, yaw_rel), the widest range
        for yaw_rel in (rel, rel + math.pi):
            q0 = ok_at(0.0, self.hover_seed, yaw_rel)
            if q0 is None:
                continue
            ends = []
            for sign in (1, -1):
                k, seed = 0, q0
                while k < n_side:
                    q = ok_at(sign * (k + 1) * step, seed, yaw_rel)
                    if q is None:
                        break
                    k, seed = k + 1, q
                ends.append(k)
            if best is None or sum(ends) > best[0]:
                best = (sum(ends), -ends[1] * step, ends[0] * step, G.wrap(yaw_rel))
        self._rect_cache[key] = None if best is None else best[1:]
        return self._rect_cache[key]

    def _too_close(self, p, w):
        # too near the table centre to stay within the normal hover's reach for FOLLOW_MIN?
        r, _ = G.polar(p, self.team)
        R = G.reach_radius(self.grasp_z + HOVER_DZ) - REACH_MARGIN
        d = float(np.linalg.norm(self.center[:2]))
        c = (d * d + r * r - R * R) / (2.0 * d * max(r, 1e-6))   # cos of half the angle in reach
        return c >= 1.0 or 2.0 * math.acos(max(c, -1.0)) < (FOLLOW_MIN + PLAN_STEP) * abs(w)

    def _window_candidate(self, tracker, name, T0, now, deadline, is_rect):
        # low hover near the point nearest the base: (t_lo, t_hi, yaw_rel) of the next window
        w = tracker.omega or 0.0
        r, th0 = G.polar(T0[:3, 3], self.team)
        for yaw in G.grasp_yaws(T0, is_rect)[:1 if is_rect else 2]:
            win = self._rect_window(name, r, G.wrap(yaw - th0))
            if win is None:
                continue
            d_lo, d_hi, yaw_rel = win
            if d_hi - d_lo < 1e-6:
                d_lo, d_hi = d_lo - 0.01, d_hi + 0.01      # only one angle works
            d_now = G.wrap(th0 - G.near_angle(self.team))
            if abs(w) < 1e-4:
                if not d_lo <= d_now <= d_hi:
                    continue
                t_in, t_out = now, now + PLAN_HORIZON
            else:
                # angles in the direction the table turns
                a, b, d = (d_lo, d_hi, d_now) if w > 0 else (-d_hi, -d_lo, -d_now)
                if a <= d <= b:
                    t_in, t_out = now, now + (b - d) / abs(w)
                else:
                    t_in = now + ((a - d) % (2.0 * math.pi)) / abs(w)
                    t_out = t_in + (b - a) / abs(w)
            t_lo = max(t_in, now + 0.3 + MIN_TRAJ / SPEED_RATIO + APPROACH_OVERHEAD)
            t_hi = t_out - RECT_FOLLOW_MIN
            if t_hi < t_lo or t_lo > deadline - 12.0 or t_in - now > PLAN_HORIZON:
                continue
            if tracker.predict(name, t_out) is not None:
                return t_lo, t_hi, yaw_rel
        return None

    def _cube_window(self, tracker, name, now, deadline):
        # step along the cube's future path: the first stretch in reach long enough to follow
        z_h = self.grasp_z + HOVER_DZ
        ts = [now + k * PLAN_STEP for k in range(int(PLAN_HORIZON / PLAN_STEP) + 1)]
        reach = []
        for t in ts:
            T = tracker.predict(name, t)
            reach.append(T is not None and self._reachable(T[:3, 3], z_h) and self._reachable(T[:3, 3], self.grasp_z))
        t_min = now + 0.3 + MIN_TRAJ / SPEED_RATIO + APPROACH_OVERHEAD
        k = 0
        while k < len(ts):
            if not reach[k]:
                k += 1
                continue
            k_end = k
            while k_end + 1 < len(ts) and reach[k_end + 1]:
                k_end += 1
            t_lo, t_hi = max(ts[k], t_min), ts[k_end] - FOLLOW_MIN
            k = k_end + 1
            if t_lo <= t_hi and t_lo <= deadline - 12.0:
                return t_lo, t_hi
        return None

    def _solve_near(self, T, q_from):
        # IK from a few seeds; the solution with the shortest move from q_from
        best = None
        for k, seed in enumerate((self._last_meet_q, self.hover_seed, q_from)):
            if seed is None or (k == 2 and best is not None):
                continue
            q = G.solve_pose(T, [seed])
            if q is None:
                continue
            d = move_duration(q_from, q)
            if best is None or d < best[0] - 1e-3:
                best = (d, q)
            if d <= MIN_TRAJ / SPEED_RATIO + 1e-6:
                break
        return None if best is None else best[1]

    def _plan(self, tracker, now, deadline):
        # the earliest meeting with any block riding the table
        w = tracker.omega or 0.0
        best = None                      # (score, t_meet, t_hi, name, is_rect, low, yaw_rel)
        for name in tracker.names():
            T0 = tracker.predict(name, now)
            if now - tracker.last_seen(name) > 10.0 or T0 is None:
                continue
            is_rect = tracker.is_rect(name)
            if is_rect or self._too_close(T0[:3, 3], w):
                cand = self._window_candidate(tracker, name, T0, now, deadline, is_rect)
                if cand is not None:
                    score = cand[0] - RECT_BONUS if is_rect else cand[0] + LOW_HOVER_COST
                    if best is None or score < best[0]:
                        best = (score, cand[0], cand[1], name, is_rect, True, cand[2])
            else:
                cand = self._cube_window(tracker, name, now, deadline)
                if cand is not None and (best is None or cand[0] < best[0]):
                    best = (cand[0], cand[0], cand[1], name, False, False, 0.0)
        if best is None:
            return None
        _, t_meet, t_hi, name, is_rect, low, yaw_rel = best
        return self._finalise_plan(tracker, name, is_rect, t_meet, t_hi, self._q(), low, yaw_rel)

    def _finalise_plan(self, tracker, name, is_rect, t_meet, t_hi, q_now, low, yaw_rel):
        # IK for the hover, then move the meeting later until the move there fits
        for _ in range(4):
            T = tracker.predict(name, t_meet)
            if T is None:
                return None
            look = False
            if low:
                p = T[:3, 3]
                yaw = G.wrap(G.polar(p, self.team)[1] + yaw_rel)
                q_meet = self._solve_near(G.top_down_pose([p[0], p[1], self.grasp_z + LOW_HOVER_DZ], yaw), q_now)
                if q_meet is None:
                    return None
            else:
                best = self._choose_yaw(T, is_rect, q_now, look=True)
                look = best is not None
                if best is None:
                    best = self._choose_yaw(T, is_rect, q_now)
                if best is None:
                    return None
                _, yaw, q_meet = best
            lead = move_duration(q_now, q_meet) + APPROACH_OVERHEAD
            need = time_in_seconds() + lead
            if t_meet >= need - 0.05:
                self._last_meet_q = q_meet
                return Plan(name, is_rect, t_meet, t_meet - lead, yaw, q_meet, low, yaw_rel, look)
            t_meet = need + 0.3
            if t_meet > t_hi:
                return None
        return None

    # ------------------------------------------------------------ follow
    def _follow(self, tracker, plan, deadline):
        # phases: lock over the block, descend, close, lift; all while moving with it
        name, is_rect, yaw = plan.name, plan.is_rect, plan.yaw
        q_ref = self._q()                # the last commanded joints
        T0 = tracker.predict(name, time_in_seconds())
        if T0 is None:
            self.last["reason"] = "target lost"
            return False
        gz = self.grasp_z
        z_cmd = fastkin.fk(q_ref)[2, 3]
        hover_dz = LOW_HOVER_DZ if plan.low else HOVER_DZ
        look_len = float(np.linalg.norm(self.H_ee_cam[:2, 3]))
        part = 1.0 if plan.look and look_len > 1e-6 else 0.0    # camera shift still to slide across
        # cubes wait for the hover camera to see them (it can't from the low hover)
        need_sighting = not plan.low and (plan.look or self._tag_in_view(fastkin.fk(q_ref), T0))
        if self._hover_blind and not self._hover_saw:
            need_sighting = False        # this camera never sees the target: trust the prediction
        phase = "lock"
        t_phase = t_prev = t_follow0 = time_in_seconds()
        t_end = min(deadline, t_follow0 + ATTEMPT_TIMEOUT)
        t_ok = None                      # since when the lock has been good
        z_hist = []                      # recent hand heights, for the blocked check
        err = 0.0
        n_seen, t_seen = 0, None         # sightings of the target from the hover
        w_ref, t_w = None, 0.0           # gripper width, to see when it stops changing
        t_cam = -1e9
        width = 0.08
        p_lift = None
        while True:
            t = time_in_seconds()
            dt = min(max(t - t_prev, 1e-3), 0.1)
            t_prev = t
            if t > t_end:
                self.last["reason"] = "follow timeout"
                return self._stop()
            T_pred = tracker.predict(name, t + LEAD)
            if T_pred is not None:
                T_b = T_pred
            elif phase != "lift":        # once lifting, the block is in the hand
                self.last["reason"] = "target lost"
                return self._stop()
            p_b = T_b[:3, 3].copy()
            # keep the same pair of faces as the block turns
            yaw_b = min(G.grasp_yaws(T_b, is_rect), key=lambda y: abs(G.wrap(y - yaw)))
            yaw = G.nearest_equivalent_yaw(yaw_b, yaw, is_rect)
            w = tracker.omega or 0.0
            # camera spot: the hand is shifted so the camera is over the block, then slides across
            shift, v_shift = np.zeros(2), np.zeros(2)
            if part > 0.0:
                full = self._look_shift(G.top_down_R(yaw))
                if phase == "descend" and err <= SLIDE_LAG:
                    part = max(0.0, part - SLIDE_SPEED / look_len * dt)
                    if part > 0.0:
                        v_shift = full * (SLIDE_SPEED / look_len)
                shift = -part * full
                p_b[:2] += shift
            v_b = np.array([-w * (p_b[1] - self.center[1]), w * (p_b[0] - self.center[0]), 0.0])
            v_b[:2] += v_shift

            # height: move z_cmd toward this phase's height
            vz = 0.0
            if phase == "lock":
                z_target = gz + hover_dz
            elif phase == "descend":
                z_target = gz if part * look_len < 0.008 else gz + SLIDE_DZ
            elif phase == "close":
                z_target = gz
            else:
                z_target = gz + LIFT_DZ
            if phase == "descend" and err > PAUSE_ERR:
                pass                     # hold the height until we catch up
            elif z_cmd > z_target:
                z_cmd = max(z_target, z_cmd - (DESCEND_SPEED if phase != "lift" else LIFT_SPEED) * dt)
                vz = -DESCEND_SPEED if z_cmd > z_target else 0.0
            elif z_cmd < z_target:
                z_cmd = min(z_target, z_cmd + LIFT_SPEED * dt)
                vz = LIFT_SPEED if z_cmd < z_target else 0.0

            # one resolved-rate step toward where the hand should be
            if phase == "lift":
                # the block is in the hand: straight up, pulled inside reach
                if p_lift is None:
                    p_lift, yaw_lift = fastkin.fk(q_ref)[:3, 3].copy(), yaw
                xy = self._inside_reach(p_lift[:2], gz + LIFT_DZ)
                x_des, R_des = np.array([xy[0], xy[1], z_cmd]), G.top_down_R(yaw_lift)
                v_ff, w_ff = np.array([0.0, 0.0, vz]), np.zeros(3)
            else:
                x_des, R_des = np.array([p_b[0], p_b[1], max(z_cmd, MIN_TCP_Z)]), G.top_down_R(yaw)
                v_ff, w_ff = v_b + np.array([0.0, 0.0, vz]), np.array([0.0, 0.0, w])
            dq, e_ref = G.diff_ik_step(q_ref, x_des, R_des, v_ff, w_ff, kp=KP, kr=KR, qd_max=QD_MAX)
            q_meas = self._q()
            q_new = q_ref + dq * LOOP_DT
            gap = np.linalg.norm(q_new - q_meas)
            if gap > LEASH:
                q_new = q_meas + (q_new - q_meas) * (LEASH / gap)
            if not barrier.is_safe(q_new, width=width):
                if phase == "lift":      # holding a block: stop lifting here
                    break
                self.last["reason"] = "barrier"
                return self._stop()
            self.arm.safe_set_joint_positions_velocities(q_new, dq)
            q_ref = q_new

            # how far the hand is from the block now (not the lead point)
            T_now = tracker.predict(name, t)
            T_meas = fastkin.fk(q_meas)
            err = 1.0 if T_now is None else float(np.hypot(T_meas[0, 3] - T_now[0, 3] - shift[0],
                                                           T_meas[1, 3] - T_now[1, 3] - shift[1]))
            yaw_err = abs(G.wrap(G.ee_yaw(T_meas[:3, :3]) - yaw))

            # look every 0.1 s while the block can be in view (not while sliding: the camera
            # moves 8 mm while a detection gets to us)
            sliding = phase == "descend" and part > 0.0
            if phase in ("lock", "descend") and not sliding and t - t_cam >= 0.1:
                t_cam = t
                for b in self._observe_into(tracker):
                    if b.name == name and (t_seen is None or b.t > t_seen):
                        n_seen, t_seen = n_seen + 1, b.t
                        self._hover_saw = True

            if phase == "lock":
                # wait for enough sightings, an open gripper and a small error for 0.25 s
                seen = True
                if need_sighting:
                    last = tracker.last_seen(name)
                    lost = last < t_follow0
                    seen = not lost and n_seen >= MIN_SIGHTINGS
                    if lost and t - t_follow0 > 2.0:
                        self._hover_blind += 1
                        self.last["reason"] = "target not seen from the hover"
                        return self._stop()
                is_open = self._width() >= OPEN_WIDTH
                if seen and is_open and err < LOCK_TOL and yaw_err < math.radians(6.0):
                    t_ok = t if t_ok is None else t_ok
                    if t - t_ok >= 0.25:
                        phase, t_phase = "descend", t
                else:
                    t_ok = None
                if t - t_phase > LOCK_TIMEOUT:
                    if not is_open:
                        if t - t_phase > GRIP_TIMEOUT:
                            self.last["reason"] = "gripper not open"
                            return self._stop()
                    elif err < 2 * LOCK_TOL:
                        phase, t_phase = "descend", t
                    else:
                        self.last["reason"] = "could not lock"
                        return self._stop()
                if err > ABORT_ERR and t - t_phase > 1.5:
                    self.last["reason"] = "tracking error"
                    return self._stop()
            elif phase == "descend":
                if err > ABORT_ERR:
                    self.last["reason"] = "tracking error"
                    return self._stop()
                # blocked: the hand stays high while the command keeps going down
                # (not while sliding or paused, when it isn't sent down)
                if part > 0.0 or err > PAUSE_ERR:
                    del z_hist[:]
                z_hist.append((t, T_meas[2, 3]))
                while len(z_hist) > 1 and t - z_hist[1][0] >= BLOCK_TIME:
                    z_hist.pop(0)
                if (t - t_phase > BLOCK_TIME + 0.2 and t - z_hist[0][0] >= BLOCK_TIME and
                        T_meas[2, 3] - z_cmd > BLOCK_LAG and z_hist[0][1] - T_meas[2, 3] < BLOCK_DROP):
                    self.last["reason"] = "descent blocked"
                    return self._stop()
                if t - t_phase > hover_dz / DESCEND_SPEED + 3.0:
                    self.last["reason"] = "descent too slow"
                    return self._stop()
                if z_cmd <= gz + 1e-4 and abs(T_meas[2, 3] - gz) < 0.004:
                    if err <= GRASP_TOL:
                        phase, t_phase = "close", t
                        # close in the background, so the arm keeps following while the fingers close
                        self._grip_thread = threading.Thread(target=self.arm.close_gripper, daemon=True)
                        self._grip_thread.start()
                    elif t - t_phase > 3.0:
                        self.last["reason"] = "not aligned at the bottom"
                        return self._stop()
            elif phase == "close":
                # lift once the width has been steady for 0.3 s (the call itself can take 5 s in Gazebo)
                w_now = self._width()
                if w_ref is None or abs(w_now - w_ref) > 5e-4:
                    w_ref, t_w = w_now, t
                if (w_now < OPEN_WIDTH and t - t_w >= 0.3 and t - t_phase >= 0.4) or t - t_phase > GRIP_TIMEOUT:
                    phase, t_phase, width = "lift", t, w_now
            elif (z_cmd >= z_target - 1e-4 and e_ref < 0.01) or t - t_phase > 6.0:
                break
            rospy.sleep(max(0.0, LOOP_DT - (time_in_seconds() - t)))
        self._settle(q_ref)
        if not self._holding():
            self.last["reason"] = "missed: gripper empty after lift"
            return False
        if fastkin.fk(self._q())[2, 3] < HANDOVER_MIN_Z:
            return self._carry_up()
        return True

    def _settle(self, q_ref):
        t_end = time_in_seconds() + 0.8
        while True:
            self.arm.safe_set_joint_positions_velocities(q_ref, np.zeros(7))
            rospy.sleep(LOOP_DT)
            if float(np.max(np.abs(self._q() - q_ref))) < 0.006 or time_in_seconds() > t_end:
                return

    def _stop(self):
        self.arm.safe_set_joint_positions_velocities(self._q(), np.zeros(7))
        return False

    def open_gripper(self, wait=True):
        # one gripper command at a time; wait=False opens while the arm moves on
        t_end = time_in_seconds() + GRIP_TIMEOUT
        while self._grip_thread is not None and self._grip_thread.is_alive() and time_in_seconds() < t_end:
            rospy.sleep(0.02)
        if self._width() >= OPEN_WIDTH:
            return
        self._grip_thread = threading.Thread(target=self.arm.open_gripper, daemon=True)
        self._grip_thread.start()
        t_end = time_in_seconds() + GRIP_TIMEOUT
        while wait and self._width() < OPEN_WIDTH and time_in_seconds() < t_end:
            rospy.sleep(0.02)

    def _carry_up(self):
        # the lift stopped low (barrier check or timeout): carry the block to the post pose,
        # the hand turned by whichever multiple of 90 degrees is the shortest move
        q = self._q()
        yaw = G.ee_yaw(fastkin.fk(q)[:3, :3])
        best = None
        for k in (0, 1, -1, 2):
            T = G.top_down_pose(poses.dynamic_post(self.team), yaw + k * math.pi / 2.0)
            q_post = G.solve_pose(T, [q, poses.turntable_view(self.team)])
            if q_post is not None and barrier.segment_safe(q, q_post, width=0.05) and \
                    (best is None or move_duration(q, q_post) < move_duration(q, best)):
                best = q_post
        if best is not None:
            self._move(best)
        return self._holding()

    def _recover(self):
        # open, back off upwards, back to the view pose
        try:
            self.open_gripper()
            q = self._q()
            T = fastkin.fk(q)
            if T[2, 3] < 0.32:
                p = T[:3, 3].copy()
                p[2] = max(p[2] + 0.10, 0.34)
                q_up = G.solve_pose(G.top_down_pose(p, G.ee_yaw(T[:3, :3])), [q])
                if q_up is not None and barrier.segment_safe(q, q_up):
                    self._move(q_up)
            if barrier.segment_safe(self._q(), self.view_q):
                self._move(self.view_q)
        except Exception as exc:         # a failed pick must not end the run
            self.last["reason"] = "%s; recover failed: %r" % (self.last["reason"], exc)

    # ------------------------------------------------------------ helpers
    def _inside_reach(self, xy, z):
        r = math.hypot(xy[0], xy[1])
        r_max = G.reach_radius(z) - REACH_MARGIN
        return np.array(xy, dtype=float) * (min(1.0, r_max / r) if r > 1e-6 else 1.0)

    def _move(self, q_target):
        if not barrier.is_safe(q_target):
            return False
        self.arm.safe_move_to_position(q_target)
        return float(np.max(np.abs(self._q() - q_target))) < 0.05

    def _wait_until(self, t_target, tracker):
        while time_in_seconds() < t_target:
            self._observe_into(tracker)
            rospy.sleep(min(0.05, t_target - time_in_seconds()))

    def _observe_into(self, tracker):
        # every new sighting goes to the tracker, which tells by motion which ride the table
        t, q = time_in_seconds(), self._q()
        prev, self._prev_obs = self._prev_obs, (t, q)
        still = (prev is not None and 0.0 < t - prev[0] <= 0.3
                 and float(np.max(np.abs(q - prev[1]))) <= STILL_SPEED * (t - prev[0]))
        new = self._fresh(observe(self.arm, self.detector, t, self.H_ee_cam), t)
        tracker.update(new, arm_still=still)
        return new

    def _fresh(self, blocks, t):
        # only detections that changed: get_detections() repeats the last frame until a new
        # one arrives, and a repeat placed with the hand's new pose would seem to move with
        # it. After a gap of over 0.3 s (a move) a first look may be old too, so it is only
        # remembered.
        gap = t - self._raw_t
        raw, out = {}, []
        for b in blocks:
            raw[b.name] = b.H_cam
            old = self._raw.get(b.name)
            if gap <= 0.3 and (old is None or not np.array_equal(old, b.H_cam)):
                out.append(b)
        self._raw, self._raw_t = raw, t
        return out

    def _q(self):
        return np.asarray(self.arm.get_positions(), dtype=float)

    def _width(self):
        return float(np.sum(self.arm.get_gripper_state()["position"]))

    def _holding(self):
        return HELD_MIN <= self._width() <= HELD_MAX
