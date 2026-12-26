import time

import numpy as np

from lib.calculateFK import FK
from grasping import wait_close_done
from poses import Poses

BLOCK = 0.050               # m, square block edge; a rectangular ("double") block is 2*BLOCK long
# GRASP_DEPTH: where the EE origin sits relative to the held block's center,
# measured along EE z (the approach direction): EE = block_center - GRASP_DEPTH * z_ee.
# With the gripper pointing down that is simply "EE height minus block-center height".
#   0.0    -> block centered on the EE origin (grip dead-center)
#   -0.012 -> EE 12 mm below the block center (Spencer's touch grasp: palm on block top)
# For a double (gripper horizontal) the same offset becomes a horizontal shift, and
# is applied that way, so the block still lands centered on the stack.
GRASP_DEPTH, CLEARANCE, HOVER = 0.0, 0.005, 0.10
DOUBLE_RETREAT_X = 0.08     # m, pull straight back (-x) off a standing double before lifting
PRE_STACK_Z = 0.55          # m, fixed pre-stack height (used when no stack is given)
PRE_STACK_ABOVE = 0.1       # m, pre-stack height above the CURRENT stack top (when a stack is given)

# Recorded pre-stack joint configs for HARDWARE: {team: {stack_top_m: [7 joints]}}.
# Generate with gen_pre_stack.py and paste here. Used only on hardware (sim=False)
# with a stack given; any height not listed falls back to live IK.
PRE_STACK_TABLE = {}

# ---- COMPETITION-DAY CALIBRATION ----
# Manual shift of the tower location per team, in meters, in the ROBOT's own
# frame (robot-base frame). Both robots face +x, so the axes mean the same
# thing on both sides:
#   [0] x: + moves the tower FORWARD (away from the robot)
#   [1] y: + moves the tower to the robot's LEFT
#   [2] z: + raises every release height (use if blocks are pressed into the
#          tower / the platform is higher than expected; - if blocks drop)
# Example: blocks land 4 mm too far right and 2 mm too close -> [0.002, 0.004, 0.0]
# Only the entry for the team you are playing (from the `team` launch arg) is used.
STACK_OFFSET = {"red":  [0.08, -0.0625, 0.0],
                "blue": [0.08, 0.0625, 0.0]}

# Lowering mode (can also be overridden per call with place_block(..., use_touch=...)).
#   False (default): move to an EXACT release height (block bottom RELEASE_GAP
#                    above the stack top), then open. Does not depend on contact
#                    sensing, which does not work reliably in Gazebo.
#   True:            aim TOUCH_OVERSHOOT below expected contact and let
#                    safe_move_to_touch stop early.
USE_TOUCH = False
RELEASE_GAP = 0.003         # m, block bottom above the stack top when the gripper opens
TOUCH_OVERSHOOT = 0.02      # m, aim this far below expected contact; touch move stops early
TOUCH_TIMEOUT = 15.0        # s, timeout for safe_move_to_touch
TOUCH_START = 0.02          # m, touch mode: move at normal speed to this far above the
                            #    expected contact, and only do the slow guarded touch from there

_fk = FK()

# Details of the most recent place_block call, for logging (final.py reads it).
# Filled in as place_block goes; does not affect what place_block does.
LAST_PLACE = {}

# Gripper pointing down; fingers open/close along base x (forward/backward).
# Columns are the EE x, y, z axes in the base frame. Same for both teams.
end_effector_down = np.array([[0, 1,  0],
                              [1, 0,  0],
                              [0, 0, -1]])


# Gripper horizontal, pointing forward (+x), for standing a rectangular block
# on end. EE x points down, fingers open/close along base y.
# Assumes the block was picked top-down (end_effector_down) with the fingers
# across its 50 mm width at the middle of its 100 mm length: its long axis is
# then along EE x, so this orientation stands it upright.
# If IK struggles with joint 7, try the wrist flipped 180 deg:
#   [[0, 0, 1], [0, -1, 0], [1, 0, 0]]
end_effector_forward = np.array([[ 0, 0, 1],
                                 [ 0, 1, 0],
                                 [-1, 0, 0]])


class Stack:
    def __init__(self, x, y, base_z):
        self.x, self.y = x, y        # stack center in robot-base frame
        self.top = base_z            # current top height of the stack
        self.blocks = []             # tracking the types of blocks in the stack

    def record_place(self, block_size, block_type):
        """Call only AFTER a confirmed successful place."""
        if block_size == "double":
            self.top += 2 * BLOCK    # rectangular block stands vertically: 100 mm tall
        else:
            self.top += BLOCK
        self.blocks.append((block_size, block_type))

    def check_height(self, measured_top):  # can use a press on top to confirm stack didn't topple
        self.top = measured_top


def make_stacks(poses: Poses):
    """Returns (tower, unused) in robot-base coordinates.

    Single-tower strategy: the tower sits at the CENTER of the 25 x 25 cm
    scoring platform. The second value is a placeholder so callers written for
    two stacks (`right, left = make_stacks(...)`) keep working. Its
    position is NaN, and place_block refuses it, so nothing can be placed on it.

    To go back to two pillars, use offsets of +-0.0625 m in y (and +0.0625 m
    in x) from the platform center: +y is the robot's left, -y its right.
    """
    cx, cy, cz = poses.scoring_platform_center
    dx, dy, dz = STACK_OFFSET[poses.team]   # competition-day calibration (see top of file)
    if any((dx, dy, dz)):
        print(f"make_stacks: applying {poses.team} STACK_OFFSET "
              f"(fwd {dx * 1e3:+.1f}, left {dy * 1e3:+.1f}, up {dz * 1e3:+.1f}) mm")
    tower = Stack(cx + dx, cy + dy, cz + dz)
    unused = Stack(np.nan, np.nan, cz)
    return tower, unused


def ee_pose_base(x, y, z, R=end_effector_down):
    """4x4 EE pose in the robot BASE frame."""
    H = np.eye(4)
    H[:3, :3] = R
    H[:3, 3] = [x, y, z]
    return H


def solve(ik, H, seed):
    """Wrapper around the lab IK solver. Returns (q, success)."""
    q, _, success, _ = ik.inverse(H, seed, method="J_pseudo", alpha=0.5)
    return q, success


def pre_stack_config(ik, seed, poses: Poses, stack=None):
    """Joint config hovering above the goal platform, gripper down.

    stack=None:  fixed height PRE_STACK_Z (original behaviour).
    stack given: PRE_STACK_ABOVE above that stack's current top, so the
                 waypoint starts low and rises with the tower (+50 mm per
                 cube, +100 mm per standing double, via stack.top). Call it
                 again before each place.
    """
    if stack is not None and np.isfinite(stack.x) and np.isfinite(stack.y):
        cx, cy = stack.x, stack.y
    else:
        cx, cy, _ = poses.scoring_platform_center
    if stack is not None and not poses.sim:
        q = PRE_STACK_TABLE.get(poses.team, {}).get(round(stack.top, 3))
        if q is not None:
            return np.array(q, dtype=float)      # recorded config, no IK needed
    if stack is None:
        heights = [PRE_STACK_Z]
    else:
        z = stack.top + PRE_STACK_ABOVE
        heights = [z, z + 0.05, z + 0.10]      # if IK can't reach it, try a bit higher
    for z in heights:
        q, ok = solve(ik, ee_pose_base(cx, cy, z), seed)
        if ok:
            return q
    raise RuntimeError("IK failed for pre-stack pose (tried z = %s)"
                       % ", ".join("%.3f" % z for z in heights))


def hand_z(arm):
    """Current end-effector height in the base frame, from FK."""
    _, T0e = _fk.forward(np.asarray(arm.get_positions(), dtype=float))
    return float(T0e[2, 3])


def place_block(arm, ik, stack, block_size="single", block_type="static", use_touch=None, skip_hover_down=False):
    """Place the held block on `stack`.

    block_size="single": square block, gripper pointing down (default).
    block_size="double": rectangular block, stood up VERTICALLY (100 mm tall)
                         with the gripper horizontal, pointing forward (+x).
    """
    if use_touch is None:
        use_touch = USE_TOUCH

    LAST_PLACE.clear()
    if not (np.isfinite(stack.x) and np.isfinite(stack.y)):
        # the placeholder second stack from make_stacks: refuse without moving
        print("place_block: this is the unused placeholder stack (no position); not placing")
        LAST_PLACE.update({"ok": False, "fail": "placeholder stack (no position)"})
        return False

    LAST_PLACE.update({"stack_xy_base": [stack.x, stack.y], "top_before": stack.top,
                       "use_touch": use_touch, "block_size": block_size,
                       "block_type": block_type, "ok": False, "fail": None})

    # --- 1. block geometry for this size ---
    if block_size == "double":
        half_h = BLOCK                 # standing on end: 100 mm tall, center 50 mm up
        R = end_effector_forward
    else:
        half_h = BLOCK / 2
        R = end_effector_down
    z_ee = R[:, 2]                     # approach direction (EE z) in the base frame

    def ee_target(bottom_z):
        """EE pose that puts the held block's bottom at bottom_z, centered on the stack."""
        center = np.array([stack.x, stack.y, bottom_z + half_h])
        if block_size == "double":
            center[0] -= 0.002 
        x, y, z = center - GRASP_DEPTH * z_ee
        return ee_pose_base(x, y, z, R)

    # --- 2. targets (base frame) ---
    H_place = ee_target(stack.top + CLEARANCE)
    H_hover = H_place.copy()
    H_hover[2, 3] += HOVER
    if use_touch:
        H_start = H_place.copy()                   # fast move ends here ...
        H_start[2, 3] += TOUCH_START
        H_low = H_place.copy()                     # ... slow touch aims down to here
        H_low[2, 3] -= TOUCH_OVERSHOOT
        z_target = H_place[2, 3]                   # where contact is expected
        targets = [H_hover, H_start, H_low]
    else:
        # exact release: block bottom RELEASE_GAP above the stack top
        H_low = ee_target(stack.top + RELEASE_GAP)
        z_target = H_low[2, 3]
        targets = [H_hover, H_low]

    # --- IK, each seeded from the previous so solutions stay consistent ---
    q_init = np.asarray(arm.get_positions(), dtype=float)
    q_score_seed = np.array([
        np.arctan2(stack.y, stack.x), 0.1, 0.0, -1.7, 0.0, 1.8,
        (0.4 if stack.y >= 0 else -2.0) if block_size == "double" else np.pi / 4.0,
    ])
    qs, seed = [], q_init
    for idx, H in enumerate(targets):
        q, ok = solve(ik, H, seed)
        if not ok and idx == 0:
            # Fallback to zero-IK scoring-side seed when coming directly from static platform
            q, ok = solve(ik, H, q_score_seed)
        if not ok:
            print(f"IK failed for stack at ({stack.x:.3f}, {stack.y:.3f}), "
                  f"top {stack.top:.3f}, {block_size}, target z {H[2, 3]:.3f}")
            LAST_PLACE["fail"] = "IK failed at target z %.3f" % H[2, 3]
            return False
        qs.append(q)
        seed = q
    q_hover, q_low = qs[0], qs[-1]

    # For a standing double, pre-solve lateral -x pullback + lift so we slide straight off the
    # standing block before lifting or swinging back across the workspace.
    q_retreat, q_retreat_up = None, None
    if block_size == "double":
        H_retreat = H_place.copy()
        H_retreat[0, 3] -= DOUBLE_RETREAT_X
        H_retreat_up = H_retreat.copy()
        H_retreat_up[2, 3] += HOVER
        q_retreat, ok_ret = solve(ik, H_retreat, q_low)
        q_retreat_up, ok_up = solve(ik, H_retreat_up, q_retreat) if ok_ret else (None, False)
        if not (ok_ret and ok_up):
            print(f"IK failed for double retreat at ({H_retreat[0, 3]:.3f}, {H_retreat[1, 3]:.3f}), "
                  f"top {stack.top:.3f}")
            LAST_PLACE["fail"] = "IK failed at double retreat"
            return False

    LAST_PLACE["target_xyz_base"] = [H_low[0, 3], H_low[1, 3], H_low[2, 3]]
    LAST_PLACE["q_targets"] = [np.asarray(q).tolist() for q in qs]

    # --- 3. move ---
    t_move = time.time()
    # Speedup: for top-down single blocks in touch mode, skip the intermediate q_hover descent stop
    # when explicitly requested (empty platform from tier-2) or already aligned above the tower.
    do_skip_hover = bool(skip_hover_down and block_size == "single" and use_touch)
    if not do_skip_hover and block_size == "single" and use_touch:
        _, T_init = _fk.forward(q_init)
        xy_err = np.hypot(T_init[0, 3] - H_start[0, 3], T_init[1, 3] - H_start[1, 3])
        if xy_err <= 0.02 and T_init[2, 3] >= H_start[2, 3] + 0.02 and T_init[2, 2] < -0.95:
            do_skip_hover = True
    if not do_skip_hover:
        arm.safe_move_to_position(q_hover)
    if use_touch:
        arm.safe_move_to_position(qs[1])           # normal speed to TOUCH_START above contact
        arm.safe_move_to_touch(q_low, timeout=TOUCH_TIMEOUT)
    else:
        arm.safe_move_to_position(q_low)
    z_now = hand_z(arm)
    print(f"  releasing {block_size}: hand z {z_now:.3f} (target {z_target:.3f}, "
          f"stack top {stack.top:.3f}, hover {H_hover[2, 3]:.3f})")
    q_act = None
    try:   # where the hand really is vs where IK said, right before letting go
        q_act = np.asarray(arm.get_positions(), dtype=float)
        _, T_act = _fk.forward(q_act)
        LAST_PLACE.update({"release_z_target": z_target, "release_z_actual": z_now,
                           "release_xyz_actual": T_act[:3, 3].tolist(),
                           "q_release_actual": q_act.tolist(),
                           "q_release_err_max": float(np.max(np.abs(q_act - np.asarray(q_low)))),
                           "gripper_before_open": arm.get_gripper_state()})
    except Exception as exc:
        LAST_PLACE["log_error"] = repr(exc)
    # Ensure any background close_gripper() thread has finished before opening
    wait_close_done()
    arm.open_gripper()
    if block_size == "double":
        # Pull straight back (-x) at the actual release height (no vertical drag), then lift up
        q_back = q_retreat
        if q_act is not None:
            H_back_live = H_place.copy()
            H_back_live[0, 3] -= DOUBLE_RETREAT_X
            H_back_live[2, 3] = z_now
            q_live, ok_live = solve(ik, H_back_live, q_act)
            if ok_live:
                q_back = q_live
        arm.safe_move_to_position(q_back)
        arm.safe_move_to_position(q_retreat_up)
    else:
        arm.safe_move_to_position(q_hover)
    LAST_PLACE["move_s"] = time.time() - t_move

    # verify block actually released before recording placement
    gstate = arm.get_gripper_state()
    jaw = float(np.sum(gstate["position"])) if gstate and "position" in gstate else 0.0
    if jaw < 0.070:
        msg = f"gripper failed to open at place (jaw={jaw:.4f}m)"
        print(f"Placement failed: {msg}; not recording placement")
        LAST_PLACE.update({"ok": False, "fail": msg})
        return False

    # --- 4. update state only after success ---
    stack.record_place(block_size, block_type)
    print(f"Placed {block_size} on stack ({stack.x:.3f}, {stack.y:.3f}); new top {stack.top:.3f}")
    LAST_PLACE.update({"ok": True, "top_after": stack.top})
    return True
