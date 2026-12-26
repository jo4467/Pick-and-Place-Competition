"""Hand camera correction for the dynamic blocks, measured on the robot by calibrate_camera.py.

Why: the real hand camera streams another size than its CameraInfo says (the calibration
files are all for 800x448): 640x480 on 12/11, and by the look of the 12/07 readings
1920x1080. Every AprilTag pose is then worked out with the wrong focal length and image
centre. Also get_H_ee_camera() is a per-team guess at the mount (red's and blue's differ by
3 cm), not a per-robot measurement. On 12/11 the turntable blocks read at least 75 mm low and
the tracker threw nearly all of them away ("no reachable block"). Nobody can fix the camera
and we do not know which robot we get. So calibrate_camera.py measures the error and saves
it to logs/camera_fix_<team>.json: in the calibration slot, or, when no correction for this
robot is saved, final.py runs it just before the dynamic part. final.py applies it to the
dynamic part only (Josh's static code has its own calibration).

The model, in the camera frame. Thirteen numbers; all zero means no correction.
  lens:  a block reported at (X, Y, Z) is really at Z' (x', y', 1), where
             u = (1 + a) X/Z + b,   v = (1 + c) Y/Z + d,   rr = u^2 + v^2,
             (x', y') = (1 + k1 rr) (u, v),   Z' = exp(log_s) (1 + kd rr) Z.
         a-d and log_s are what a wrong focal length and image centre do to an AprilTag
         pose: the direction is off by a linear map of the pixel, the depth by the focal
         ratio. k1 and kd are the lens distortion the detector ignores: it bends the view
         direction and changes a tag's size in pixels (so its depth) away from the centre.
  mount: the camera is really at get_H_ee_camera() @ [R(wx, wy, wz) | (tx, ty, tz)].

It is fitted to the turntable's blocks seen from about 8 arm poses: the dynamic part's view,
and places 0.22-0.55 m from the table. The blocks ride one rigid table turning about a
vertical axis, so block i in view v at time t is at angle
    phi_i + omega t + delta_v + eps_v (t - mid-time of view v)
about the table's centre, radius r_i, height h. The table's centre, height h and speed omega
are fitted too: the TAs place the table by hand, and its height may not be the handout's
0.200 m. delta_v and eps_v (one per view) allow for a speed that drifts. A still table works
too (omega 0).
The arm's joint angles say where the camera was in each view, and that pins the camera's
scale. From one view alone the model can put the readings on circles in many wrong ways:
every fit of the 12/07 robot readings, which come from one view, did that.
"""
import json
import math
import os
import socket
import time

import numpy as np

import dynamic_geometry as G

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")       # not in git
VERSION = 2
NAMES = ("a", "b", "c", "d", "log_s", "k1", "kd", "wx", "wy", "wz", "tx", "ty", "tz")
ZERO = np.zeros(len(NAMES))
# Weak priors (one sigma) keep the fit well posed when some readings are missing. They are
# centred on lens_guess() (what the stream's real size implies) and are wide: on 12/11 the
# 640x480 stream needed about a 0.07, b 0.15, log_s -0.06 more than no correction.
PRIOR = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.1, 0.2, 0.1, 0.1, 0.1, 0.04, 0.04, 0.04])
# a fitted value this far from lens_guess() is not believed: 20 % focal or depth, 0.35 rad
# aim, distortion 3-4 times the calibration files', 14 deg, 8 cm
LIMITS = np.array([0.2, 0.35, 0.2, 0.35, 0.2, 0.3, 0.5, 0.25, 0.25, 0.25, 0.08, 0.08, 0.08])
SIGMA_XY, SIGMA_DEPTH = 0.004, 0.012   # m: one sighting, across and along the line of sight
HUBER = 2.5                  # residuals past this many sigma count less (tag flips, tilted blocks)
TABLE_CENTER_SIGMA = 0.05    # m: the table's centre from the handout spot (placed by hand)
DELTA_SIGMA = 1.0            # rad: one view's table angle off omega t (speed drift, timing)
SPEED_SIGMA = 0.02           # rad/s: one view's table speed off the main view's
MOVE_MIN = 0.03              # m a block must move within a view to give the table's speed
MAX_POINTS = 3000
# when the fit is believed
MIN_VIEWS, MIN_PER_VIEW = 4, 20   # arm poses with at least this many sightings
MIN_BLOCKS = 3
MAX_ERR = 0.015              # m, 90th percentile of a corrected sighting's distance from its block
# h: a correction is used this long after it was measured (another day's camera may stream
# another size), and a failed calibration does not replace a good one this recent
KEEP_GOOD_H = 12.0


def fix_file(team):
    """Where the correction for the team's robot is saved (red's and blue's are kept apart)."""
    return os.path.join(LOGS, "camera_fix_%s.json" % team)


def rot(w):
    w = np.asarray(w, dtype=float)
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * K @ K


def mount(theta):
    """The camera's pose in the nominal camera frame (get_H_ee_camera() @ this is the real one)."""
    M = np.eye(4)
    M[:3, :3] = rot(theta[7:10])
    M[:3, 3] = theta[10:13]
    return M


def lens(P, theta):
    """Reported camera-frame positions (N, 3) -> where the blocks really are in the camera frame."""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    a, b, c, d, log_s, k1, kd = theta[:7]
    z = P[:, 2]
    u, v = (1.0 + a) * P[:, 0] / z + b, (1.0 + c) * P[:, 1] / z + d
    rr = u * u + v * v
    zt = math.exp(log_s) * (1.0 + kd * rr) * z
    bend = 1.0 + k1 * rr
    return np.stack([bend * u * zt, bend * v * zt, zt], axis=1)


def to_base(T_base_cam, P, theta):
    """Base-frame positions of readings P (N, 3) taken with nominal camera poses T_base_cam (N, 4, 4)."""
    M = mount(theta)
    Pc = lens(P, theta) @ M[:3, :3].T + M[:3, 3]
    return np.einsum("nij,nj->ni", T_base_cam[:, :3, :3], Pc) + T_base_cam[:, :3, 3]


class FixedDetector(object):
    """An ObjectDetector with the correction applied; anything else goes to the real one."""

    def __init__(self, detector, theta):
        self._detector = detector
        self.theta = np.array(theta, dtype=float)
        self._H = np.asarray(detector.get_H_ee_camera(), dtype=float) @ mount(self.theta)

    def get_H_ee_camera(self):
        return self._H.copy()

    def get_detections(self):
        out = []
        for name, H in self._detector.get_detections():
            H = np.array(H, dtype=float)
            H[:3, 3] = lens(H[:3, 3], self.theta)[0]
            out.append((name, H))
        return out

    def __getattr__(self, name):
        return getattr(self._detector, name)


def load(sim, team, path=None, host=None, now=None):
    """(theta, message). theta is None when no saved correction applies to this run: it must have
    been measured on this computer, for this team, in Gazebo or on the robot as this run is,
    under KEEP_GOOD_H ago, and have passed its checks."""
    path = fix_file(team) if path is None else path
    if not os.path.exists(path):
        return None, "No camera correction saved for the %s team on this computer." % team
    try:
        with open(path) as f:
            rec = json.load(f)
        theta = np.array(rec["theta"], dtype=float)
        assert rec.get("version") == VERSION and theta.shape == ZERO.shape
    except Exception as e:
        return None, "Camera correction %s unreadable (%s): not used." % (path, e)
    where = "Gazebo" if rec.get("sim") else "the robot"
    if bool(rec.get("sim")) != bool(sim):
        return None, "The saved camera correction was measured in %s: not used here." % where
    host = socket.gethostname() if host is None else host
    if rec.get("host") != host:
        return None, ("The saved camera correction was measured on computer %r, this is %r: not "
                      "used." % (rec.get("host"), host))
    if rec.get("team") != team:
        return None, "The saved camera correction is for the %s team: not used for %s." % (rec.get("team"), team)
    if not rec.get("ok"):
        return None, "The saved camera correction failed its checks (%s): not used." % rec.get("why")
    age_h = ((time.time() if now is None else now) - float(rec.get("time", 0.0))) / 3600.0
    if age_h > KEEP_GOOD_H:
        return None, "The saved camera correction is from %s (%.0f h ago): too old, not used." % (
            rec.get("date"), age_h)
    return theta, "Camera correction from %s (%.1f h ago, %s team): %s" % (
        rec.get("date"), age_h, rec.get("team"), describe(theta))


def for_dynamic(detector, sim, team, path=None):
    """(the detector the dynamic part should use, message)."""
    theta, msg = load(sim, team, path)
    return (detector if theta is None else FixedDetector(detector, theta)), msg


def describe(theta):
    a, b, c, d, log_s, k1, kd = theta[:7]
    return ("depth x%.3f, view direction scaled (%.3f, %.3f) and shifted (%+.3f, %+.3f) rad, "
            "distortion %+.3f (depth %+.3f), mount turned %.1f deg and moved %.0f mm" % (
                math.exp(log_s), 1 + a, 1 + c, b, d, k1, kd, math.degrees(np.linalg.norm(theta[7:10])),
                1e3 * np.linalg.norm(theta[10:13])))


# ------------------------------------------------------------------ fitting
def _lm(f, x, iters=60):
    """Levenberg-Marquardt on f(x) (residual vector), numeric Jacobian."""
    r = f(x)
    cost = float(r @ r)
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for i in range(len(x)):
            h = 1e-6 * max(1.0, abs(x[i]))
            xp = x.copy()
            xp[i] += h
            J[:, i] = (f(xp) - r) / h
        A, g = J.T @ J, J.T @ r
        D = np.diag(np.diag(A) + 1e-9)
        while lam < 1e10:
            dx = -np.linalg.solve(A + lam * D, g)
            r2 = f(x + dx)
            c2 = float(r2 @ r2)
            if c2 < cost:
                break
            lam *= 5.0
        else:
            return x
        x, r = x + dx, r2
        done = cost - c2 < 1e-10 * cost + 1e-12
        cost, lam = c2, max(lam / 5.0, 1e-9)
        if done:
            break
    return x


def _table_init(p, k, circled):
    """Turntable centre and per-block radii by a linear fit: |p - c|^2 = r_k^2 over all sightings."""
    m = np.isin(k, circled)
    n = len(circled)
    if not m.any():
        return np.zeros(2), np.zeros(0)
    idx = np.searchsorted(circled, k[m])
    A = np.zeros((int(m.sum()), 2 + n))
    A[:, :2] = 2.0 * p[m, :2]
    A[np.arange(len(idx)), 2 + idx] = 1.0
    b = (p[m, :2] ** 2).sum(axis=1)
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    c = s[:2]
    return c, np.sqrt(np.maximum(s[2:] + c @ c, 1e-6))


def lens_guess(camera_info, image_wh):
    """Starting point and prior centre: the lens part of theta for a camera that streams
    image_wh = (W, H) but whose CameraInfo camera_info = (fx, fy, cx, cy, w, h) is for another
    size, assuming the same lens scaled by sqrt(W/w * H/h) and the image centre in the middle.
    12/11: 640x480 read as 800x448 gives focal 582 (the 12/11 static scan says ~591); 12/07:
    a 1920x1080 stream (readings up to 63 deg off axis) gives 1514. Zero if either is unknown."""
    th = ZERO.copy()
    if not camera_info or not image_wh:
        return th
    fx, fy, cx, cy, w, h = [float(v) for v in camera_info]
    W, H = [float(v) for v in image_wh]
    if (W, H) == (w, h) or min(W, H, w, h) <= 0:
        return th
    k = math.sqrt(W / w * H / h)
    f = math.sqrt(fx * fy) * k
    th[:5] = fx / f - 1.0, (cx - W / 2.0) / f, fy / f - 1.0, (cy - H / 2.0) / f, math.log(k)
    return th


def _p90(x):
    return float(np.percentile(np.abs(x), 90)) if len(x) else float("nan")


def fit(table, half, center=None, table_center=None):
    """Fit the correction and the turntable.

    table: [(view, T_base_cam, name, P, t)]: sightings of blocks riding the turntable, from
        several arm poses: camera-frame position P with the nominal camera pose T_base_cam
        (fk(q) @ get_H_ee_camera()) at time t; view numbers the arm poses (0 = the main one).
    half: a block centre's height above the table (half a cube).
    center: lens_guess(), the priors' centre and the first start (zero is the second).
    table_center: (x, y) where the handout puts the table's centre, if known.
    Returns (theta, report).
    """
    center = ZERO.copy() if center is None else np.asarray(center, dtype=float)
    if len(table) > MAX_POINTS:
        table = table[::int(math.ceil(len(table) / float(MAX_POINTS)))]
    V0 = np.array([s[0] for s in table], dtype=int)
    T = np.array([s[1] for s in table], dtype=float).reshape(-1, 4, 4)
    P = np.array([s[3] for s in table], dtype=float).reshape(-1, 3)
    names = sorted({s[2] for s in table})
    k = np.array([names.index(s[2]) for s in table], dtype=int)
    t = np.array([s[4] for s in table], dtype=float)
    views = sorted(set(V0.tolist()))
    v = np.array([views.index(x) for x in V0], dtype=int)
    nk, nv = len(names), len(views)
    t = t - (t.min() if len(t) else 0.0)
    tc = None if table_center is None else np.asarray(table_center, dtype=float)[:2]
    sig = np.array([SIGMA_XY, SIGMA_XY, SIGMA_DEPTH])
    tm = np.array([0.5 * (t[v == i].min() + t[v == i].max()) for i in range(nv)])
    o_c, o_h, o_w, o_d = len(NAMES), len(NAMES) + 2, len(NAMES) + 3, len(NAMES) + 4
    o_e = o_d + max(nv - 1, 0)
    o_r = o_e + max(nv - 1, 0)
    o_p = o_r + nk

    def unpack(x):
        dl = np.concatenate([[0.0], x[o_d:o_e]]) if nv else np.zeros(0)
        ep = np.concatenate([[0.0], x[o_e:o_r]]) if nv else np.zeros(0)
        return x[:o_c], x[o_c:o_h], x[o_h], x[o_w], dl, ep, x[o_r:o_p], x[o_p:o_p + nk]

    def where(x):
        _, c, h, w, dl, ep, r, ph = unpack(x)
        a = ph[k] + w * t + dl[v] + ep[v] * (t - tm[v])
        return np.stack([c[0] + r[k] * np.cos(a), c[1] + r[k] * np.sin(a), np.full(len(t), h)], axis=1)

    def residuals(x):
        th, c = x[:o_c], x[o_c:o_h]
        out = [(th - center) / PRIOR, x[o_d:o_e] / DELTA_SIGMA, x[o_e:o_r] / SPEED_SIGMA]
        if tc is not None:
            out.append((c - tc) / TABLE_CENTER_SIGMA)
        if len(P):
            d = to_base(T, P, th) - where(x)
            out.append((np.einsum("nji,nj->ni", T[:, :3, :3], d) / sig).ravel())
        return np.concatenate(out)

    def start(th0):
        p = to_base(T, P, th0)
        moved = [j for j in range(nk) if any(np.linalg.norm(np.ptp(p[(k == j) & (v == i), :2], axis=0)) >= MOVE_MIN
                                             for i in range(nv) if np.sum((k == j) & (v == i)) >= 3)]
        if len(moved) >= 2:
            c0 = _table_init(p, k, np.array(moved, dtype=int))[0]
        else:
            c0 = tc if tc is not None else (np.median(p[:, :2], axis=0) if len(p) else np.zeros(2))
        ang = np.arctan2(p[:, 1] - c0[1], p[:, 0] - c0[0])
        rates = []
        for j in moved:
            for i in range(nv):
                m = (k == j) & (v == i)
                if np.sum(m) >= 3 and np.ptp(t[m]) >= 1.0:
                    rates.append(np.polyfit(t[m], np.unwrap(ang[m]), 1)[0])
        w0 = float(np.median(rates)) if rates else 0.0
        r0 = np.array([np.median(np.linalg.norm(p[k == j, :2] - c0, axis=1)) for j in range(nk)])
        e = ang - w0 * t
        ph0 = np.array([math.atan2(np.mean(np.sin(e[k == j])), np.mean(np.cos(e[k == j]))) for j in range(nk)])
        h0 = float(np.median(p[:, 2])) if len(p) else 0.0
        return np.concatenate([th0, c0, [h0, w0], np.zeros(2 * max(nv - 1, 0)), r0, ph0])

    def solve(th0):
        x = start(th0)
        wt = np.ones(len(residuals(x)))
        n_prior = len(residuals(x)) - 3 * len(P)
        for _ in range(3):               # Huber weights by reweighting
            x = _lm(lambda y: np.sqrt(wt) * residuals(y), x)
            u = np.abs(residuals(x)) / HUBER
            wt = np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-12))
            wt[:n_prior] = 1.0
        return x, float(np.sum(wt * residuals(x) ** 2))

    starts = [center] + ([ZERO] if np.any(center != 0) else [])
    x = min((solve(th0) for th0 in starts), key=lambda xc: xc[1])[0]
    theta, c, h, w = unpack(x)[:4]

    per_view = np.bincount(v, minlength=nv) if nv else np.zeros(0, dtype=int)
    rep = {"sightings": len(table), "blocks": nk, "views": int(np.sum(per_view >= MIN_PER_VIEW)),
           "table_center": [float(c[0]), float(c[1])], "table_surface": float(h - half),
           "table_speed": float(w), "half": float(half)}
    if len(P):
        truth = where(x)
        e0 = np.linalg.norm(to_base(T, P, ZERO) - truth, axis=1)
        e1 = np.linalg.norm(to_base(T, P, theta) - truth, axis=1)
        main = v == 0
        rep.update(err_before=_p90(e0), err_after=_p90(e1),
                   main_err_before=float(np.median(e0[main])), main_err_after=float(np.median(e1[main])),
                   main_dz_before=float(np.median(to_base(T[main], P[main], ZERO)[:, 2] - h)))
    why, warn = [], []
    if rep["views"] < MIN_VIEWS or nk < MIN_BLOCKS:
        why.append("too little seen (%d blocks; %d views with %d+ sightings, needs %d blocks and %d views)"
                   % (nk, rep["views"], MIN_PER_VIEW, MIN_BLOCKS, MIN_VIEWS))
    else:
        if rep["err_after"] > MAX_ERR:
            why.append("readings still disagree by %.0f mm" % (1e3 * rep["err_after"]))
        lo, hi = G.SURFACE_Z + G.SURFACE_WINDOW[0], G.SURFACE_Z + G.SURFACE_WINDOW[1]
        if not lo <= rep["table_surface"] <= hi:
            why.append("table surface found at z %.3f m (believable: %.3f-%.3f)" % (rep["table_surface"], lo, hi))
        if tc is not None and np.linalg.norm(c - tc) > G.CENTER_MAX_OFFSET:
            why.append("table centre found %.0f cm from the handout spot" % (1e2 * np.linalg.norm(c - tc)))
    if views and views[0] != 0:
        warn.append("nothing seen from the dynamic part's view")
    big = [n for n, val, lim in zip(NAMES, theta - center, LIMITS) if abs(val) > lim]
    if big:
        why.append("implausibly large correction (%s)" % ", ".join(big))
    rep.update(ok=not why, why="; ".join(why), warnings=warn, theta=[float(val) for val in theta],
               guess=[float(val) for val in center], names=list(NAMES))
    return theta, rep


# ------------------------------------------------------------------ records
def observations(rec):
    """fit()'s table from a calibrate_camera.py recording."""
    table = []
    for i, look in enumerate(rec["looks"]):
        T = np.array(look["T_base_cam"], dtype=float)
        last = {}
        for t, name, H in look["readings"]:
            if "dynamic" not in name:
                continue
            p = np.array(H, dtype=float).reshape(4, 4)[:3, 3]
            if name in last and np.all(p == last[name]):     # the same frame read twice
                continue
            last[name] = p
            table.append((i, T, name, p, float(t)))
    return table


def fit_record(rec):
    return fit(observations(rec), rec["half"], center=lens_guess(rec.get("camera_info"), rec.get("image_wh")),
               table_center=rec.get("table_center"))


def keeps_good(rec, path=None):
    """A good correction for rec's computer, mode and team, under KEEP_GOOD_H old, is in path: its date."""
    path = fix_file(rec["team"]) if path is None else path
    try:
        with open(path) as f:
            old = json.load(f)
    except Exception:
        return None
    if (old.get("ok") and old.get("host") == rec["host"] and bool(old.get("sim")) == bool(rec["sim"])
            and old.get("team") == rec["team"]
            and 0.0 <= rec["time"] - float(old.get("time", 0.0)) < 3600.0 * KEEP_GOOD_H):
        return old.get("date")
    return None


def save(theta, rep, rec, path=None):
    """Save a fit of recording rec (when and where it was measured, not when it was fitted)."""
    path = fix_file(rec["team"]) if path is None else path
    out = {"version": VERSION, "time": rec["time"], "date": rec["date"], "host": rec["host"],
           "sim": rec["sim"], "team": rec["team"], "ok": bool(rep["ok"]), "why": rep["why"],
           "theta": [float(v) for v in theta], "recording": rec.get("file"), "report": rep}
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
