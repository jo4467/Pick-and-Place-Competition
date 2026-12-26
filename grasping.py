"""Static block detection, grasp planning, and execution in robot-base coordinates."""

from dataclasses import dataclass
import re
from pathlib import Path
import threading
import numpy as np
import rospy
import fastkin

from core.utils import time_in_seconds
from lib.calculateFK import FK
from lib.IK_position_null import IK
from poses import Poses

BLOCK_SIZE = 0.050 # 50mm cube
# tune by running "python final.py calibrate"
# applies meter offsets for grasping static blocks in X and Y world axes respectively
GRASP_XY_OFFSET = {
    "red": (0.020, 0.000),
    "blue": (0.005, 0.010),
}


def get_grasp_xy_offset(team, sim=False):
    if sim:
        return (0.0, 0.0)
    return tuple(GRASP_XY_OFFSET.get(team, (0.0, 0.0)))


def save_grasp_xy_offset(team, dx, dy):
    dx, dy = round(float(dx), 4), round(float(dy), 4)
    GRASP_XY_OFFSET[team] = (dx, dy)
    path = Path(__file__).resolve()
    text = path.read_text()
    pattern = rf'("{team}"\s*:\s*)\([^)]*\)'
    updated, n = re.subn(pattern, rf"\g<1>({dx:.4f}, {dy:.4f})", text, count=1)
    if n != 1:
        raise RuntimeError(f"Could not find GRASP_XY_OFFSET entry for team={team!r} in {path}")
    path.write_text(updated)
    return (dx, dy)


# --------------------------------------------
#           Block & geometry helpers
# --------------------------------------------

_close_thread = None

# tooling to run close_gripper() in a separate thread
# this is done to mitigate the long timeout that's built into it - otherwise the robot sits for 15 seconds
def wait_close_done(timeout=17.0):
    """Wait (in ROS time) for any background close_gripper() thread to finish before opening."""
    global _close_thread
    if _close_thread is not None:
        t0 = time_in_seconds()
        while _close_thread.is_alive() and (time_in_seconds() - t0) < timeout and not rospy.is_shutdown():
            rospy.sleep(0.02)
        if not _close_thread.is_alive():
            _close_thread = None


def close_gripper_fast(arm, settle_s=0.5, min_s=0.8, max_s=15.5):
    """Run arm.close_gripper() in a background thread and return once the jaw settles.
    min_s is the minimum time to let the gripper close before moving the arm"
    settle_s is amount of time to wait after the gripper stops closing to move the arm
    max_s is the maximum amount of time before moving the arm
    """
    global _close_thread
    wait_close_done()
    t = threading.Thread(target=arm.close_gripper, daemon=True)
    _close_thread = t
    t.start()

    def width():
        st = arm.get_gripper_state()
        return float(np.sum(st["position"])) if st and "position" in st else None

    t0 = time_in_seconds()
    w_ref, t_steady = width(), t0
    while t.is_alive():
        now = time_in_seconds()
        w = width()
        if w is not None:
            if w_ref is None or abs(w - w_ref) > 5e-4:
                w_ref, t_steady = w, now
            if w < 0.068 and (now - t_steady) >= settle_s and (now - t0) >= min_s:
                break
        if (now - t0) >= max_s:
            break
        rospy.sleep(0.02)


@dataclass
class Block:
    name: str
    position: np.ndarray # [x, y, z] center in base frame
    yaw: float           # side angle in rad (long axis for rectangular blocks)
    is_rect: bool = False

    @property
    def top_z(self):
        return float(self.position[2] + BLOCK_SIZE / 2.0)

    def grasp_yaws(self):
        # grip rectangle block along thin (50mm) side
        if self.is_rect:
            return [self.yaw + np.pi / 2.0]
        return [self.yaw, self.yaw + np.pi / 2.0]


def fuse_block_poses(name, transforms):
    # combine multiple base-frame detections into one flat-resting Block
    is_rect = "rect" in name.lower()
    pos = np.median([T[:3, 3] for T in transforms], axis=0)

    # project a horizontal block axis onto XY (since we know blocks are flat on the platform)
    yaws = []
    for T in transforms:
        R = T[:3, :3]
        if is_rect:
            axis = R[:2, 0] # local X is always the 100mm long axis
        else:
            up_idx = int(np.argmax(np.abs(R[2, :])))
            axis = R[:2, 1 if up_idx == 0 else 0]
        yaws.append(np.arctan2(axis[1], axis[0]))

    # circular mean mod pi (rect, 180-deg symmetry) or pi/2 (cube, 90-deg symmetry)
    fold = 2.0 if is_rect else 4.0
    yaws = np.asarray(yaws)
    yaw = float(np.arctan2(np.mean(np.sin(fold * yaws)), np.mean(np.cos(fold * yaws))) / fold)
    return Block(name=name, position=pos, yaw=yaw, is_rect=is_rect)


def top_down_pose(position, grip_yaw):
    # position is the desired [x,y,z] pose of end effector
    # grip_yaw is the desired angle of end effector
    # returns these vals as a 4x4 pose in the robot's base frame for use with IK
    c, s = np.cos(grip_yaw), np.sin(grip_yaw)
    T = np.eye(4)
    T[:3, 0] = [-s, c, 0.0]
    T[:3, 1] = [c, s, 0.0]
    T[:3, 2] = [0.0, 0.0, -1.0]
    T[:3, 3] = position
    return T


# checkers to see if other detected blocks interfere with proposed grasping positions
def obb_2d_clearance(center_a, half_a, angle_a, center_b, half_b, angle_b):
    # 2D separating-axis clearance between two oriented rectangles (>0 clear, <=0 overlapping)
    ca, sa = np.cos(angle_a), np.sin(angle_a)
    cb, sb = np.cos(angle_b), np.sin(angle_b)
    ua, va = np.array([ca, sa]), np.array([-sa, ca])
    ub, vb = np.array([cb, sb]), np.array([-sb, cb])
    d = np.asarray(center_b) - np.asarray(center_a)

    # project center offset and box half-extents onto all 4 rectangle edge normals
    return float(max(
        abs(np.dot(d, ax))
        - (half_a[0] * abs(np.dot(ua, ax)) + half_a[1] * abs(np.dot(va, ax)))
        - (half_b[0] * abs(np.dot(ub, ax)) + half_b[1] * abs(np.dot(vb, ax)))
        for ax in (ua, va, ub, vb)
    ))


def grasp_side_clearance(target, grip_yaw, all_blocks):
    # min 2D gap [m] between the open fingers and any neighbor at or above target height
    # open gripper: 80mm gap, each finger ~27mm thick (along y_ee) x 22mm wide (along x_ee)
    y_ee = np.array([np.cos(grip_yaw), np.sin(grip_yaw)])
    finger_offset = (0.080 + 0.027) / 2.0
    finger_half = (0.027 / 2.0, 0.022 / 2.0)
    left_c = target.position[:2] + finger_offset * y_ee
    right_c = target.position[:2] - finger_offset * y_ee
    ignore_below_z = target.position[2] - BLOCK_SIZE / 2.0 + 0.005 # ignore supporting block underneath

    min_clear = float("inf")
    for other in all_blocks:
        if other.name == target.name or other.top_z <= ignore_below_z:
            continue
        other_len = 0.100 if other.is_rect else BLOCK_SIZE
        other_half = (other_len / 2.0, BLOCK_SIZE / 2.0)
        c_left = obb_2d_clearance(left_c, finger_half, grip_yaw, other.position[:2], other_half, other.yaw)
        c_right = obb_2d_clearance(right_c, finger_half, grip_yaw, other.position[:2], other_half, other.yaw)
        min_clear = min(min_clear, c_left, c_right)
    return min_clear


# --------------------------------------------
#           StaticGrasper class
# --------------------------------------------
class StaticGrasper:
    # grab da blocks

    def __init__(self, arm, detector, poses: Poses, fk=None, ik=None, use_touch=True, fastik=False):
        self.arm = arm
        self.detector = detector
        self.poses = poses
        self.fk = fk if fk is not None else FK()
        self.ik = ik if ik is not None else IK(linear_tol=1e-3, angular_tol=5e-3, max_steps=500)
        self.H_ee_camera = detector.get_H_ee_camera()
        self.use_touch = use_touch
        self.fastik = fastik
        q_preset = poses.get_preset("view_static")
        q_view = self.solve_ik(poses.view_static_transform(), q_preset, arm.neutral_position())
        if q_view is None:
            rospy.logwarn("IK failed for VIEW_STATIC_POSE; falling back to joint preset")
            q_view = q_preset
        self._q_view = q_view
        self._ik_seeds = (self._q_view, arm.neutral_position())
        self.last_timings = {}

    def detect_static_blocks(self, n_samples=5, sample_dt=0.05):
        # move to view_static (if not already there) and average poses of all static blocks
        if not np.allclose(self.arm.get_positions(), self._q_view, atol=0.02):
            if not self._move_to(self._q_view):
                raise RuntimeError("Failed to reach view_static preset")
            rospy.sleep(0.3)

        _, T_base_ee = self.fk.forward(self.arm.get_positions())
        center = self.poses.static_platform_center
        observations = {}

        for i in range(max(1, n_samples)):
            for name, T_cam_block in self.detector.get_detections():
                if "static" not in name.lower():
                    continue
                T_base = self.poses.get_block_pose_base(T_cam_block, T_base_ee, self.H_ee_camera)
                p = T_base[:3, 3]
                # generous filter to account for variations in platform placement while ignoring any blocks already stacked
                on_static_side = (p[1] * center[1] > 0.0) and (abs(p[1] - center[1]) <= 0.30)
                if (0.25 <= p[0] <= 0.95) and on_static_side and (p[2] >= self.poses.surface_z - 0.10):
                    observations.setdefault(name, []).append(T_base)
            if i + 1 < n_samples:
                rospy.sleep(sample_dt)

        blocks = [fuse_block_poses(name, ts) for name, ts in observations.items()]
        if blocks:
            # snap block z to physical layers (0.225m or 0.275m) using relative heights among cubes to account for a camera's ~constant Z bias
            # the rectangle is always on layer 0 (0.225m)
            cube_zs = [b.position[2] for b in blocks if not b.is_rect]
            min_cube_z = min(cube_zs) if cube_zs else None
            ref_z = (
                min_cube_z
                if (min_cube_z is not None and min_cube_z < self.poses.surface_z + 0.040)
                else self.poses.surface_z + BLOCK_SIZE / 2.0
            )
            cam_pos = (T_base_ee @ self.H_ee_camera)[:3, 3]
            off_x, off_y = get_grasp_xy_offset(self.poses.team, sim=self.poses.sim)
            for b in blocks:
                layer = 0 if b.is_rect else max(0, int(round((b.position[2] - ref_z) / BLOCK_SIZE)))
                z_snap = self.poses.surface_z + (layer + 0.5) * BLOCK_SIZE
                # scale X and Y measurements by the proportion by which Z was incorrect
                # NOTE: not sure this actually improves anything, but it works (alongside calibrating fixed offsets) so we're keeping it
                dz_meas = b.position[2] - cam_pos[2]
                if abs(dz_meas) > 1e-3:
                    scale = (z_snap - cam_pos[2]) / dz_meas
                    b.position[0] = cam_pos[0] + scale * (b.position[0] - cam_pos[0])
                    b.position[1] = cam_pos[1] + scale * (b.position[1] - cam_pos[1])
                b.position[2] = z_snap
                b.position[0] += off_x
                b.position[1] += off_y
        return blocks

    def select_grasp_order(self, blocks):
        # pick higher layers first
        def sort_key(b):
            layer = int(round((b.position[2] - self.poses.surface_z) / BLOCK_SIZE))
            # break tie by best clearance
            best_clear = max(grasp_side_clearance(b, yaw, blocks) for yaw in b.grasp_yaws())
            return (layer, best_clear)

        return sorted(blocks, key=sort_key, reverse=True)

    # helper to attempt IK solutions over given seeds until one is found
    def solve_ik(self, T_target, *seeds):
        if (self.fastik):
            print("Solving with fastik")
            for q_seed in seeds:
                q, ok = fastkin.ik(T_target, q_seed)
                if ok:
                    return q
        for q_seed in seeds:
            q, _, ok, _ = self.ik.inverse(T_target, q_seed, alpha=0.5)
            if ok:
                return q
        return None

    def plan_grasp(self, target: Block, all_blocks):
        # return aligned, side-clear (q_pregrasp, q_descend) waypoints, or None
        scored = [(grasp_side_clearance(target, yaw, all_blocks), yaw) for yaw in target.grasp_yaws()]
        scored = sorted([(c, y) for c, y in scored if c >= 0.004], reverse=True) # >= 4mm clearance
        if not scored:
            return None

        z_pregrasp = target.top_z + 0.05 # 5cm above block top
        if self.use_touch:
            # aim slightly below the expected point of the palm hitting the top of the block
            # this is in order to ensure it actually contacts the block each time for a consistent grip
            min_ee_z = target.position[2] - BLOCK_SIZE / 2.0 + 0.0091 + 0.003
            z_descend = max(target.top_z - 0.037 - 0.005, min_ee_z)
        else:
            # from testing we decided to always use_touch for both grasping and stacking
            # keeping this in for reference though
            z_descend = float(target.position[2]) # grip centered vertically

        q_curr = self.arm.get_positions()
        _, T_curr = self.fk.forward(q_curr)
        # seed from static-side _ik_seeds first when arm is on the scoring side or not top-down
        # helps IK work quickly and safely
        on_static_side = (T_curr[1, 3] * self.poses.static_platform_center[1] >= 0) and (T_curr[2, 2] < -0.7)
        pre_seeds = (q_curr, *self._ik_seeds) if on_static_side else (*self._ik_seeds, q_curr)
        _, T_ref = (None, T_curr) if on_static_side else self.fk.forward(self._q_view)
        y_curr = T_ref[:2, 1]

        for _, axis_yaw in scored:
            # try the 180-deg-symmetric EE orientation closer to reference EE angle first
            y_vec = np.array([np.cos(axis_yaw), np.sin(axis_yaw)])
            yaws = (axis_yaw, axis_yaw + np.pi) if np.dot(y_curr, y_vec) >= 0 else (axis_yaw + np.pi, axis_yaw)

            for grip_yaw in yaws:
                # find pre-grasp configuration (right above block)
                T_pre = top_down_pose([target.position[0], target.position[1], z_pregrasp], grip_yaw)
                q_pre = self.solve_ik(T_pre, *pre_seeds) # TODO
                if q_pre is None:
                    continue

                # find descent grasping configuration
                T_desc = top_down_pose([target.position[0], target.position[1], z_descend], grip_yaw)
                q_desc = self.solve_ik(T_desc, q_pre) # seed with q_pre for straight vertical descent
                if q_desc is not None:
                    return q_pre, q_desc

        return None

    def _move_to(self, q, tol=0.02):
        self.arm.safe_move_to_position(q)
        return bool(np.allclose(self.arm.get_positions(), q, atol=tol))

    def _gripper_width(self):
        state = self.arm.get_gripper_state()
        return float(np.sum(state["position"])) if state and "position" in state else 0.0

    def grasp_block(self, target: Block, all_blocks, plan=None):
        # full pick sequence for one static block; returns True if block is verified in gripper
        timings = {}
        self.last_timings = timings

        t = time_in_seconds()
        if plan is None:
            plan = self.plan_grasp(target, all_blocks)
        timings["plan"] = round(time_in_seconds() - t, 3)
        if plan is None:
            rospy.logwarn("No clear, reachable grasp found for %s", target.name)
            return False
        q_pregrasp, q_descend = plan

        # skip open_gripper() when already open
        t = time_in_seconds()
        if self._gripper_width() < 0.074:
            wait_close_done()
            self.arm.open_gripper()
        timings["open"] = round(time_in_seconds() - t, 3)

        t = time_in_seconds()
        reached_pre = self._move_to(q_pregrasp)
        timings["pregrasp"] = round(time_in_seconds() - t, 3)
        if not reached_pre:
            return False

        t = time_in_seconds()
        if self.use_touch:
            self.arm.safe_move_to_touch(q_descend, timeout=15.0)
            timings["descend"] = round(time_in_seconds() - t, 3)
            # abort if a fingertip clipped the block top instead of descending to palm contact
            _, T_now = self.fk.forward(self.arm.get_positions())
            if T_now[2, 3] > target.top_z:
                rospy.logwarn("Touch stopped too high for %s (z=%.3f > %.3f); aborting", target.name, T_now[2, 3], target.top_z)
                self._move_to(q_pregrasp)
                return False
        else:
            # again, we decided to always use_touch, but leaving this branch here for reference
            reached_desc = self._move_to(q_descend)
            timings["descend"] = round(time_in_seconds() - t, 3)
            if not reached_desc:
                self._move_to(q_pregrasp)
                return False

        t = time_in_seconds()
        # run close_gripper() in a background thread and return once jaw settles
        close_gripper_fast(self.arm)
        timings["close"] = round(time_in_seconds() - t, 3)

        t = time_in_seconds()
        self._move_to(q_pregrasp)
        timings["lift"] = round(time_in_seconds() - t, 3)

        # gripping block measures ~35mm on hardware, ~51mm in sim
        # ~0mm if empty, ~80mm if stuck open
        if not (0.020 <= self._gripper_width() <= 0.060):
            rospy.logwarn("Grasp verification failed for %s", target.name)
            t = time_in_seconds()
            wait_close_done()
            if self._gripper_width() < 0.074:
                self.arm.open_gripper()
            timings["reopen"] = round(time_in_seconds() - t, 3)
            return False
        return True


if __name__ == "__main__":
    # testing stuff, not relevant for competition code
    from core.interfaces import ArmController, ObjectDetector

    team = rospy.get_param("team").strip().lower()
    rospy.init_node("static_grasping_test")

    arm = ArmController()
    detector = ObjectDetector()
    poses = Poses(team)
    grasper = StaticGrasper(arm, detector, poses)

    blocks = grasper.detect_static_blocks()
    ordered = grasper.select_grasp_order(blocks)
    print(f"Detected {len(blocks)} static block(s):")
    for b in ordered:
        print(f"  {b.name}: pos={np.round(b.position, 4)}, yaw={np.degrees(b.yaw):.1f} deg, rect={b.is_rect}")

    if ordered:
        input(f"Press ENTER to grasp {ordered[0].name}...")
        ok = grasper.grasp_block(ordered[0], blocks)
        print("Grasp succeeded:" if ok else "Grasp failed:", ordered[0].name)