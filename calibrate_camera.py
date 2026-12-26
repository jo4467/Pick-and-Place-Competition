"""Measure this robot's hand camera error and save a correction for the dynamic blocks.

`python3 final.py` runs it by itself after the static blocks, just before the dynamic part,
when no correction measured on this robot for this team in the last 12 h is saved
(in_match below). It can also be run on its own, with the turntable spinning with its blocks
(the static platform does not matter):

    python3 calibrate_camera.py

It takes about 1.5-2 minutes and only looks (no grasping). The arm watches the turntable for
15 s from the dynamic part's view, then 4 s from each of about 8 places 0.22-0.55 m from the
table, near and far, from above and from the sides. It fits camera_fix's model together
with where the turntable is, how high, and how fast it turns (none of them assumed). It
prints how far off the camera was before and after, and saves the correction to
logs/camera_fix_<team>.json. For the next 12 h, `python3 final.py` on this computer uses it
for that team's dynamic blocks (not for Josh's static ones). The raw readings go to
logs/camera_cal_<date>_<team>.json and everything it prints to the .txt beside it, also
when it stops partway (an error or Ctrl-C).

    python3 calibrate_camera.py refit logs/camera_cal_<date>_<team>.json

fits a saved recording again and saves that instead (no robot needed).

The arm stays above z 0.34 m the whole time, over any block on any platform: every view and
every move between views is checked with barrier.is_safe / segment_safe at that height. From
final.py it first moves to the dynamic part's view, as the dynamic part would (checked with
segment_safe), and it ends there; a full static tower on the goal platform stays clear of the
arm (offline/test_camera_fix.py).
"""
import json
import math
import os
import socket
import sys
import time
import traceback

import numpy as np

import rospy
from core.utils import time_in_seconds

import barrier
import camera_fix
import dynamic_geometry as G
import fastkin
import poses as poses_mod

START = np.array([-0.01779206, -0.76012354, 0.01978261, -2.34205014, 0.02984053, 1.54119353, 0.75344866])
CLEAR_MARGIN = 0.14          # m above barrier.BARRIER_Z: the whole arm stays above z 0.34
# m from the camera to a spot on the table's near half where the blocks pass: the dynamic
# view sees them at 0.28-0.71 m, the hover at 0.15-0.3 m. Views at several distances are what
# pin the camera's scale: from one view alone the fit can be wrong in many ways (12/07).
DEPTHS = (0.22, 0.32, 0.45, 0.55)
VIEWS_PER_DEPTH = 2
AIM_RADIUS = 0.15            # m from the table's centre toward the robot
# (elevation, azimuth) in deg of the camera seen from that spot; azimuth 0 = toward the base
DIRECTIONS = ((70, 0), (55, -35), (55, 35), (85, 0), (45, 0), (60, -60), (60, 60))
ROLLS = (0.0, 90.0, -90.0, 180.0)    # deg about the optical axis, tried in turn for IK
MAIN_LOOK = 15.0             # s at the dynamic part's view (gives the table's speed)
VIEW_LOOK = 4.0              # s at each other view
# the view above the table: the dynamic part's hover seed (hand down, TCP 0.10 m above the
# table) raised so the whole arm clears z 0.34 (0.371); the camera is ~0.2 m above the blocks
ABOVE_TABLE_RAISE = 0.08     # m
STILL = 0.005                # rad/s: a table turning slower than this is reported as not turning
ARRIVED = 0.05               # rad: a move that ends further than this from its goal (any joint) stopped short
SETTLE = 0.3                 # s after a move before reading
POLL = 1.0 / 30.0            # s between reads of the detector


# ------------------------------------------------------------------ views
def _turn(v, u):
    """Rotation taking unit vector v to unit vector u."""
    k = np.cross(v, u)
    s, c = float(np.linalg.norm(k)), float(np.dot(v, u))
    if s < 1e-9:
        return np.eye(3)
    k = k / s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + s * K + (1.0 - c) * K @ K


def camera_pose(target, depth, elev, az, spot, roll):
    """Camera pose (base frame) depth from target, which lands at image point spot."""
    t = np.asarray(target, dtype=float)
    a = math.atan2(-t[1], -t[0]) + math.radians(az)
    e = math.radians(elev)
    C = t + depth * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    z = (t - C) / depth
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z]) @ camera_fix.rot([0.0, 0.0, math.radians(roll)])
    v = np.array([spot[0], spot[1], 1.0])
    R = R @ _turn(v / np.linalg.norm(v), np.array([0.0, 0.0, 1.0]))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, C
    return T


def _solve(T_ee, seeds):
    for s in seeds:
        q, ok = fastkin.ik(T_ee, s)
        if ok and barrier.is_safe(q, margin=CLEAR_MARGIN):
            return q
    return None


def plan_views(team, target, H_ee_cam, q_now):
    """Joint configurations for the views of the table around target, in the order to visit them."""
    H_inv = np.linalg.inv(H_ee_cam)
    seeds = [poses_mod.turntable_view(team), poses_mod.turntable_hover_seed(team), START]
    views = []
    for i, depth in enumerate(DEPTHS):
        used = set()
        for j in range(VIEWS_PER_DEPTH):
            for k in range(len(DIRECTIONS)):
                n = (VIEWS_PER_DEPTH * i + j + k) % len(DIRECTIONS)
                if n in used:
                    continue
                elev, az = DIRECTIONS[n]
                q = None
                for roll in ROLLS:
                    q = _solve(camera_pose(target, depth, elev, az, (0.0, 0.0), roll) @ H_inv, views[-1:] + seeds)
                    if q is not None:
                        break
                if q is not None:
                    views.append(q)
                    used.add(n)
                    break
    above = above_table_view(team)
    if above is not None:
        views.append(above)
    ordered, q = [], np.asarray(q_now, dtype=float)
    while views:                         # nearest first (move time goes with the largest joint change)
        i = int(np.argmin([np.max(np.abs(v - q)) for v in views]))
        q = views.pop(i)
        ordered.append(q)
    return ordered


def above_table_view(team):
    q0 = poses_mod.turntable_hover_seed(team)
    T = fastkin.fk(q0)
    T[2, 3] += ABOVE_TABLE_RAISE
    return _solve(T, [q0])


def _move(arm, q):
    """safe_move_to_position(q); None if the arm got there, else why not. The simulator or the
    robot can abort a move (Gazebo 12/12: "Exceeded Error Threshold on panda_joint4")."""
    arm.safe_move_to_position(q)
    off = float(np.max(np.abs(np.asarray(arm.get_positions(), dtype=float) - q)))
    return None if off <= ARRIVED else "the move stopped short (a joint is %.2f rad off)" % off


def go(arm, q, vias):
    """Move to q if the straight joint path (or one through a via) stays above z 0.34. None if
    the arm got there, else why not."""
    q = np.asarray(q, dtype=float)
    q_now = np.asarray(arm.get_positions(), dtype=float)
    if barrier.segment_safe(q_now, q, margin=CLEAR_MARGIN):
        return _move(arm, q)
    for v in vias:
        v = np.asarray(v, dtype=float)
        if barrier.segment_safe(q_now, v, margin=CLEAR_MARGIN) and barrier.segment_safe(v, q, margin=CLEAR_MARGIN):
            return _move(arm, v) or _move(arm, q)
    return "no path that stays above z 0.34"


def to_start(arm, say, tries=2):
    """Move to START (tried again if a move stops short); True if the arm is there."""
    for i in range(tries):
        why = _move(arm, START)
        if why is None:
            return True
        say("Start pose: %s%s" % (why, "; trying again." if i + 1 < tries else "."))
    return False


def look(arm, detector, H_ee_cam, seconds, kind, keep):
    """Read the detector for `seconds` with the arm still; one recording entry."""
    rospy.sleep(SETTLE)
    q = np.asarray(arm.get_positions(), dtype=float)
    T = fastkin.fk(q) @ H_ee_cam
    readings = []
    t_end = time_in_seconds() + seconds
    while True:
        t = time_in_seconds()
        if t >= t_end:
            break
        for name, H in detector.get_detections():
            if keep(name):
                readings.append([round(t, 4), name, [round(float(v), 6) for v in np.asarray(H).ravel()]])
        rospy.sleep(POLL)
    return {"kind": kind, "q": q.tolist(), "T_base_cam": T.tolist(), "readings": readings}


def camera_topics(timeout=3.0):
    """(CameraInfo as (fx, fy, cx, cy, width, height), the stream's (width, height)); None where
    nothing came. Read like Josh's check_env.py (on 12/11: 800x448 and 640x480)."""
    try:
        from sensor_msgs.msg import CameraInfo, Image
    except Exception:
        return None, None
    info = image = None
    for topic in ("/camera/camera_info", "/camera_info"):
        try:
            m = rospy.wait_for_message(topic, CameraInfo, timeout=timeout)
            info = (m.K[0], m.K[4], m.K[2], m.K[5], m.width, m.height)
            break
        except Exception:
            pass
    for topic in ("/camera/image_raw", "/image_raw"):
        try:
            m = rospy.wait_for_message(topic, Image, timeout=timeout)
            image = (m.width, m.height)
            break
        except Exception:
            pass
    return info, image


def _rough_center(look, rec):
    """The table's centre at block height from the main look, with the lens the stream size
    implies; None if the blocks did not move enough to tell."""
    if not look["readings"]:
        return None
    P = np.array([np.array(r[2]).reshape(4, 4)[:3, 3] for r in look["readings"]])
    T = np.repeat(np.array(look["T_base_cam"])[None], len(P), axis=0)
    p = camera_fix.to_base(T, P, camera_fix.lens_guess(rec["camera_info"], rec["image_wh"]))
    names = sorted({r[1] for r in look["readings"]})
    k = np.array([names.index(r[1]) for r in look["readings"]])
    moved = [j for j in range(len(names)) if np.linalg.norm(np.ptp(p[k == j, :2], axis=0)) >= camera_fix.MOVE_MIN]
    if len(moved) < 2:
        return None
    c = camera_fix._table_init(p, k, np.array(moved))[0]
    if np.linalg.norm(c - np.array(rec["table_center"])) > G.CENTER_MAX_OFFSET:
        return None
    return np.array([c[0], c[1], float(np.clip(np.median(p[:, 2]), G.SURFACE_Z + G.SURFACE_WINDOW[0],
                                               G.SURFACE_Z + G.SURFACE_WINDOW[1]))])


def record(arm, detector, team, sim, say=print, camera=camera_topics, rec=None, end=START):
    """Watch the turntable from the dynamic part's view, then from places around it, then go to
    end; return the recording (filled into rec as it goes, so a run that stops partway keeps
    its readings)."""
    H = np.asarray(detector.get_H_ee_camera(), dtype=float)
    half = G.CUBE_EDGE / 2.0
    rec = {} if rec is None else rec
    rec.update({"version": camera_fix.VERSION, "team": team, "sim": bool(sim), "host": socket.gethostname(),
           "time": time.time(), "date": time.strftime("%Y-%m-%d %H:%M:%S"), "H_ee_camera": H.tolist(),
           "half": half, "table_center": G.handout_center(team)[:2].tolist(), "looks": []})
    if sim:
        # Gazebo's camera matches its CameraInfo; and on the VM, gzserver crashed twice after
        # this read its image (12/12; not proven to be the cause)
        info = wh = None
    else:
        info, wh = camera()
    rec["camera_info"] = None if info is None else [float(v) for v in info]
    rec["image_wh"] = None if wh is None else [int(v) for v in wh]
    if sim:
        say("Gazebo: camera topics not read; the fit starts from no correction.")
    elif info is None or wh is None:
        say("Camera stream size or CameraInfo not received; the fit starts from no correction.")
    else:
        say("Camera stream %dx%d, CameraInfo for %dx%d%s." % (wh[0], wh[1], info[4], info[5],
            "" if tuple(wh) == (info[4], info[5]) else " (MISMATCH: the fit starts from the matching lens)"))

    def riding(name):
        return "dynamic" in name

    q_main = poses_mod.turntable_view(team)
    vias = [q_main, START]
    center = G.handout_center(team) + np.array([0.0, 0.0, half])
    why = go(arm, q_main, [START])
    if why is None:
        say("Watching the turntable for %.0f s from the dynamic part's view..." % MAIN_LOOK)
        main = look(arm, detector, H, MAIN_LOOK, "table", riding)
        rec["looks"].append(main)
        say("  %d sightings of %d blocks" % (len(main["readings"]), len({r[1] for r in main["readings"]})))
        c = _rough_center(main, rec)
        if c is not None:
            center = c
    else:
        say("Dynamic part's view: %s, skipped." % why)
    toward_base = -center[:2] / np.linalg.norm(center[:2])
    target = center + AIM_RADIUS * np.append(toward_base, 0.0)
    views = plan_views(team, target, H, arm.get_positions())
    say("Watching it from %d more places, %.0f s each..." % (len(views), VIEW_LOOK))
    for i, q in enumerate(views):
        why = go(arm, q, vias)
        if why is not None:
            say("  view %d: %s, skipped" % (i + 1, why))
            continue
        lk = look(arm, detector, H, VIEW_LOOK, "table", riding)
        rec["looks"].append(lk)
        say("  view %d of %d: %d sightings of %d blocks" % (i + 1, len(views), len(lk["readings"]),
                                                           len({r[1] for r in lk["readings"]})))
    why = go(arm, end, vias)
    if why is not None:
        say("Moving back: %s; the arm stays here." % why)
    return rec


# ------------------------------------------------------------------ report
def _mm(v):
    return "%+.0f mm" % (1e3 * v)


def report_lines(rep):
    lines = ["Seen: %d sightings of %d turntable blocks; %d views with enough of them."
             % (rep["sightings"], rep["blocks"], rep["views"])]
    if "err_after" in rep:
        lines.append("From the dynamic part's view, blocks read %.0f mm off (%.0f mm %s) before, %.0f mm after."
                     % (1e3 * rep["main_err_before"], 1e3 * abs(rep["main_dz_before"]),
                        "low" if rep["main_dz_before"] < 0 else "high", 1e3 * rep["main_err_after"]))
        lines.append("All views, 90%% of sightings within: %.0f mm before, %.0f mm after."
                     % (1e3 * rep["err_before"], 1e3 * rep["err_after"]))
        if abs(rep["table_speed"]) < STILL:
            turning = "not turning (its centre cannot be measured)"
        else:
            turning = "centre (%.3f, %.3f), turning %.3f rad/s" % (rep["table_center"][0], rep["table_center"][1],
                                                                   rep["table_speed"])
        lines.append("Turntable: surface z %.3f m (handout %.3f), %s." % (rep["table_surface"], G.SURFACE_Z, turning))
    lines.append("Correction: " + camera_fix.describe(np.array(rep["theta"])))
    lines += ["Warning: " + w for w in rep["warnings"]]
    return lines


def fit_and_save(rec, say=print):
    theta, rep = camera_fix.fit_record(rec)
    for line in report_lines(rep):
        say(line)
    path = camera_fix.fix_file(rec["team"])
    if rep["ok"]:
        camera_fix.save(theta, rep, rec)
        say("OK: saved to %s. final.py uses it for the %s team's dynamic blocks on this computer for %.0f h."
            % (path, rec["team"], camera_fix.KEEP_GOOD_H))
        return theta, rep
    kept = camera_fix.keeps_good(rec)
    if kept:
        failed = os.path.join(camera_fix.LOGS, "camera_fix_%s_failed.json" % rec["team"])
        camera_fix.save(theta, rep, rec, path=failed)
        say("NOT USED: %s. final.py keeps the good correction from %s (this one is in %s)."
            % (rep["why"], kept, failed))
    else:
        camera_fix.save(theta, rep, rec)
        say("NOT USED: %s. Saved as failed in %s: the dynamic part runs without a correction, and "
            "the next final.py measures again." % (rep["why"], path))
    say("Send %s and the .txt beside it to Kimberly." % rec.get("file"))
    return theta, rep


def logs_dir():
    d = camera_fix.LOGS
    if not os.path.isdir(d):
        os.makedirs(d)
    return d


def save_recording(rec, path=None):
    rec["file"] = path or os.path.join(logs_dir(), "camera_cal_%s_%s.json" % (time.strftime("%Y%m%d_%H%M%S"),
                                                                            rec["team"]))
    with open(rec["file"], "w") as f:
        json.dump(rec, f)
    return rec["file"]


def teed(path):
    """say(): print a line and add it to the text file at path."""
    def say(*parts):
        line = " ".join(str(p) for p in parts)
        print(line)
        with open(path, "a") as f:
            f.write(line + "\n")
    return say


def run(arm, detector, team, sim, base, say, camera=camera_topics, end=START):
    """Record, save the readings to base + '.json', fit and save the correction. The readings
    are saved even if it stops partway (an error or Ctrl-C)."""
    rec = {}
    t0 = time_in_seconds()
    try:
        record(arm, detector, team, sim, say=say, camera=camera, rec=rec, end=end)
        say("Recorded in %.0f s; saved to %s. Fitting..." % (time_in_seconds() - t0, save_recording(rec, base + ".json")))
        return fit_and_save(rec, say)
    except BaseException:
        say(traceback.format_exc())
        if rec.get("looks") and "file" not in rec:
            say("Stopped partway; the readings so far are in %s." % save_recording(rec, base + ".json"))
        say("Send %s.json and %s.txt to Kimberly." % (base, base))
        raise


def in_match(arm, detector, team, sim, camera=camera_topics):
    """For final.py, just before the dynamic part: unless a correction measured on this robot
    for this team in the last camera_fix.KEEP_GOOD_H hours is saved, measure one now (about
    2 min). It starts and ends at the dynamic part's view, where the dynamic part starts.
    None if a saved correction is used, else what happened (for the run log)."""
    theta, msg = camera_fix.load(sim, team)
    if theta is not None:
        return None
    base = os.path.join(logs_dir(), "camera_cal_%s_%s" % (time.strftime("%Y%m%d_%H%M%S"), team))
    say = teed(base + ".txt")
    say("%s Calibrating the camera now (about 2 min; %s team, %s, computer %s)."
        % (msg, team, "Gazebo" if sim else "robot", socket.gethostname()))
    out = {"ok": False, "why": None, "recording": base + ".json"}
    t0 = time_in_seconds()
    q_view = poses_mod.turntable_view(team)
    if barrier.segment_safe(arm.get_positions(), q_view):
        out["why"] = _move(arm, q_view)
    else:
        out["why"] = "no path to the dynamic part's view that stays above the barrier"
    if out["why"] is not None:
        say("Not calibrating: %s." % out["why"])
    else:
        try:
            _, rep = run(arm, detector, team, sim, base, say, camera=camera, end=q_view)
            out.update(ok=bool(rep["ok"]), why=rep["why"] or None)
        except Exception as e:           # Ctrl-C still stops final.py
            out["why"] = "error: %r" % (e,)
            say("The calibration stopped (%s); going on to the dynamic blocks." % out["why"])
            try:
                go(arm, q_view, [START])
            except Exception:
                pass
    out["seconds"] = round(time_in_seconds() - t0, 1)
    return out


def main():
    args = [a for a in rospy.myargv()[1:] if not a.startswith("-")] if hasattr(rospy, "myargv") else sys.argv[1:]
    if args and args[0] == "refit":
        with open(args[1]) as f:
            rec = json.load(f)
        rec.setdefault("file", args[1])
        fit_and_save(rec)
        return
    if args:
        print("Run 'python3 calibrate_camera.py' or 'python3 calibrate_camera.py refit <recording>'.")
        return
    from core.interfaces import ArmController, ObjectDetector
    try:
        team = rospy.get_param("team").strip().lower()
    except KeyError:
        print("Team must be red or blue - make sure you are running final.launch!")
        return
    rospy.init_node("team_script")
    arm = ArmController()
    detector = ObjectDetector()
    sim = bool(rospy.get_param("/use_sim_time", False))
    base = os.path.join(logs_dir(), "camera_cal_%s_%s" % (time.strftime("%Y%m%d_%H%M%S"), team))
    say = teed(base + ".txt")
    try:
        say("Camera calibration, %s team, %s, computer %s." % (team, "Gazebo" if sim else "robot",
                                                               socket.gethostname()))
        if not to_start(arm, say):
            say("The arm is not at the start pose, so the views cannot be planned safely. Check the "
                "robot and run it again. Nothing was measured or saved.")
            return
        input("Turntable spinning with blocks? Press ENTER to start.\n")
        run(arm, detector, team, sim, base, say)
    finally:
        print("Everything printed above is also in %s.txt" % base)


if __name__ == "__main__":
    main()
