"""
Turntable tracker: which blocks ride the table, how fast it turns, where it is.

    tracker.update(blocks, arm_still)   # Blocks (name, is_dynamic, is_rect, T_base, t)
    tracker.omega                       # rad/s about base +z, None until fitted
    tracker.predict(name, t)            # 4x4 pose in the base frame at ROS time t, or None
    tracker.names()                     # blocks riding the table
    tracker.last_seen(name)

* Riding the table: a block that moved MOVE_DIST over at least MOVE_SPAN while the
  arm stood still. Names come from tag numbers, not from where a block is.
* Speed: one least-squares fit on the unwrapped polar angle of every riding block
  over the last HORIZON s, leaving out sightings of tilted blocks.
* Position: each block's angle, radius, height and face yaw (relative to its
  radius), averaged over its newest sightings (weights fade over RECENT s) and
  carried forward at that speed. The speed needs the long memory, the position
  must not have it: the hover sightings after the blind approach must win.
* Centre: each riding block moves at right angles to its radius, v = w x (p - c),
  which is linear in (w, w cx, w cy). Velocities come from CHUNK-long pieces of
  track, arm still. Once the fit is certain to CENTER_STD it is passed to
  dynamic_geometry.
* Height: the median centre height of arm-still sightings of riding blocks, less
  half a block, once SURFACE_MIN are in.
* Kept out: sightings above or below table height (a held block, or wrong camera
  numbers), and anything beyond dynamic_geometry.table_gate.
"""
import math

import numpy as np

import dynamic_geometry as G

HORIZON = 6.0          # s of sightings kept for the speed fit
MAX_AGE = 15.0         # s, no prediction for a block not seen this long
MIN_SPAN = 0.5         # s of sightings needed for a speed
RECENT = 1.0           # s, position memory
TILT_MAX = math.radians(12.0)   # tilted more: not used for the speed
MOVE_DIST = 0.010      # m, a block that moved this far ...
MOVE_SPAN = 0.5        # s, ... over at least this long (arm still) rides the table
MOVE_KEEP = 3.0        # s of arm-still sightings kept for that test
HEIGHT_BAND = (-0.05, 0.07)   # m, block centre height above the surface that counts as on a table
CHUNK = 1.0            # s, one velocity for the centre fit from this much of one block's track
CHUNK_GAP = 0.3        # s, a longer gap ends the piece
CHUNK_MIN = 5          # sightings in one piece
CENTER_STD = 0.010     # m, use the fitted centre once it is this certain
CENTER_MIN_BLOCKS = 2
CENTER_MOVE = 0.003    # m, smaller changes of the fit are not passed on
MAX_ROWS = 400         # pieces kept for the centre fit
SURFACE_MIN = 15       # arm-still sightings of riding blocks before the table height is used
SURFACE_KEEP = 300     # newest sightings kept for it
SURFACE_MOVE = 0.002   # m, smaller changes of the height are not passed on


class SimpleTurntableTracker(object):

    def __init__(self, team):
        self.team = team
        G.reset_turntable_center(team)  # a new tracker is a new run: the table may have moved
        self.omega = None
        self.omega_span = 0.0          # s of data behind the speed
        self.omega_std = None          # rad/s, from the fit's residuals
        self._hist = {}                # name -> [(t, r, theta, z, R, rel yaw, level, (x, y))]
        self._rect = {}
        self._models = {}
        self._moving = set()           # names seen riding the table
        self._still = {}               # name -> [(t, x, y)] arm-still sightings, for the moving test
        self._chunk = {}               # name -> [(t, x, y)] the piece of track being gathered
        self._rows = []                # (name, x, y, vx, vy), one per finished piece
        self._zs = []                  # arm-still heights of riding blocks

    def update(self, blocks, arm_still):
        changed = False
        for b in blocks:
            T = np.asarray(b.T_base, dtype=float)
            p = T[:3, 3]
            r, th = G.polar(p, self.team)
            if not HEIGHT_BAND[0] <= p[2] - G.SURFACE_Z <= HEIGHT_BAND[1] or r > G.table_gate(self.team):
                continue
            h = self._hist.setdefault(b.name, [])
            if h and b.t <= h[-1][0] + 1e-6:
                continue
            # seen again after a long break: start afresh (the angle would unwrap wrongly)
            if h and b.t - h[-1][0] > HORIZON:
                del h[:]
            self._rect[b.name] = b.is_rect
            rel = G.grasp_yaws(T, b.is_rect)[0] - th      # face yaw relative to the radius
            level = float(np.max(np.abs(T[2, :3]))) >= math.cos(TILT_MAX)
            h.append((float(b.t), r, th, float(p[2]), T[:3, :3].copy(), rel, level, (float(p[0]), float(p[1]))))
            while len(h) > 2 and h[0][0] < b.t - HORIZON:
                h.pop(0)
            if arm_still:
                self._note_still(b.name, float(b.t), p)
            else:
                self._chunk.pop(b.name, None)   # a moving camera smears positions: end the piece
            changed = True
        if changed:
            self._fit_surface()
            self._fit_center()
            self._fit()

    def _note_still(self, name, t, p):
        s_new = (t, float(p[0]), float(p[1]))
        if name in self._moving:
            self._zs = (self._zs + [float(p[2])])[-SURFACE_KEEP:]
        else:
            s = self._still.setdefault(name, [])
            s.append(s_new)
            while s[0][0] < t - MOVE_KEEP:
                s.pop(0)
            if t - s[0][0] >= MOVE_SPAN:
                a = np.mean([q[1:] for q in s if q[0] <= s[0][0] + 0.25], axis=0)
                b = np.mean([q[1:] for q in s if q[0] >= t - 0.25], axis=0)
                if np.linalg.norm(b - a) >= MOVE_DIST:
                    self._moving.add(name)
                    del self._still[name]
        c = self._chunk.setdefault(name, [])
        if c and t - c[-1][0] > CHUNK_GAP:
            del c[:]
        c.append(s_new)
        if t - c[0][0] >= CHUNK:
            if len(c) >= CHUNK_MIN:
                arr = np.array(c)
                tt = arr[:, 0] - arr[:, 0].mean()
                v = tt @ (arr[:, 1:] - arr[:, 1:].mean(axis=0)) / float(tt @ tt)
                self._rows = (self._rows + [(name, arr[:, 1].mean(), arr[:, 2].mean(), v[0], v[1])])[-MAX_ROWS:]
            del c[:]

    def _fit_center(self):
        rows = [r for r in self._rows if r[0] in self._moving]
        if len(rows) < 3 or len(set(r[0] for r in rows)) < CENTER_MIN_BLOCKS:
            return
        # vx = -w (y - cy), vy = w (x - cx): unknowns w, w cy, w cx
        A = np.zeros((2 * len(rows), 3))
        y = np.zeros(2 * len(rows))
        for i, (_, px, py, vx, vy) in enumerate(rows):
            A[2 * i], y[2 * i] = (-py, 1.0, 0.0), vx
            A[2 * i + 1], y[2 * i + 1] = (px, 0.0, -1.0), vy
        sol, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
        w, wcy, wcx = sol
        if rank < 3 or abs(w) < 1e-3:           # a (nearly) still table gives no centre
            return
        res = y - A @ sol
        cov = np.linalg.pinv(A.T @ A) * float(res @ res) / max(len(y) - 3, 1)
        J = np.array([[-wcx / w ** 2, 0.0, 1.0 / w], [-wcy / w ** 2, 1.0 / w, 0.0]])
        if math.sqrt(max(0.0, float(np.trace(J @ cov @ J.T)))) > CENTER_STD:
            return
        c = np.array([wcx / w, wcy / w])
        if (not G.center_is_fitted(self.team) or np.linalg.norm(c - G.turntable_center(self.team)[:2]) > CENTER_MOVE) \
                and G.set_turntable_center(self.team, c):
            self._recompute_polar()

    def _fit_surface(self):
        if len(self._zs) < SURFACE_MIN:
            return
        z = float(np.median(self._zs)) - G.CUBE_EDGE / 2.0
        if not G.surface_is_measured(self.team) or abs(z - G.surface_z(self.team)) > SURFACE_MOVE:
            G.set_surface_z(self.team, z)

    def _recompute_polar(self):
        # the centre moved: polar coordinates of every sighting again
        for name, h in self._hist.items():
            for i, s in enumerate(h):
                p = np.array([s[7][0], s[7][1], s[3]])
                r, th = G.polar(p, self.team)
                rel = G.grasp_yaws(_pose(s[4], p), self._rect[name])[0] - th
                h[i] = (s[0], r, th, s[3], s[4], rel, s[6], s[7])

    def _fit(self):
        unwrapped = {}
        for name, h in self._hist.items():
            if name in self._moving and h:
                unwrapped[name] = (np.array([s[0] for s in h]), np.unwrap([s[2] for s in h]))
        for level_only in (True, False):     # tilted sightings only if there is nothing else
            num = den = span = 0.0
            used = []
            for name, (ts, ths) in unwrapped.items():
                if level_only:
                    ok = np.array([s[6] for s in self._hist[name]])
                    ts, ths = ts[ok], ths[ok]
                if len(ts) >= 2:
                    dt, dth = ts - ts.mean(), ths - ths.mean()
                    num += float(dt @ dth)
                    den += float(dt @ dt)
                    span = max(span, ts[-1] - ts[0])
                    used.append((dt, dth))
            if den > 0.0 and span >= MIN_SPAN:
                self.omega = num / den
                self.omega_span = span
                rss = sum(float(np.sum((dy - self.omega * dx) ** 2)) for dx, dy in used)
                dof = sum(len(dx) for dx, _ in used) - len(used) - 1
                self.omega_std = math.sqrt(rss / dof / den) if dof > 0 else None
                break
        w = self.omega or 0.0
        for name, (ts, ths) in unwrapped.items():
            h = self._hist[name]
            a = np.exp((ts - ts[-1]) / RECENT)
            a = a / a.sum()
            th_ref = float(a @ (ths - w * (ts - ts[-1])))
            sym = 2.0 if self._rect[name] else 4.0
            rel = np.array([s[5] for s in h])
            rel_mean = math.atan2(a @ np.sin(sym * rel), a @ np.cos(sym * rel)) / sym
            self._models[name] = (ts[-1], th_ref, float(a @ [s[1] for s in h]), float(a @ [s[3] for s in h]),
                                  rel_mean, h[-1][4])

    def names(self):
        return [n for n, h in self._hist.items() if h and n in self._moving]

    def last_seen(self, name):
        return self._hist[name][-1][0]

    def is_rect(self, name):
        return self._rect[name]

    def predict(self, name, t):
        m = self._models.get(name)
        if m is None or t - m[0] > MAX_AGE:
            return None
        t_ref, th_ref, r, z, rel, R_last = m
        th = th_ref + (self.omega or 0.0) * (t - t_ref)
        # turn the latest orientation so its face yaw is th + rel
        is_rect = self._rect[name]
        yaw_now = G.grasp_yaws(_pose(R_last, np.zeros(3)), is_rect)[0]
        R = G.rotz(G.nearest_equivalent_yaw(th + rel, yaw_now, is_rect) - yaw_now) @ R_last
        return _pose(R, G.from_polar(r, th, self.team, z))


def _pose(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T
