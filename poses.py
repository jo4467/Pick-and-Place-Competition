"""
Team geometry and named joint configurations (one file for every track).

Combined from two files: the Poses class with the platform views, and the
turntable poses the dynamic code uses. Both ways in give the same numbers:

    poses.Poses(team).get_preset("view_turntable")
    poses.turntable_view(team)

T_a_b maps coordinates from frame b into frame a. Distances are metres; joint
configurations are seven angles in radians. Everything is in the robot BASE
frame except what to_world() returns.

Presets:
  view_static          above the static platform
  view_scoring         above the goal platform
  view_turntable       start of every dynamic pick: sees the reachable side of
                       the turntable and what is about to arrive
  view_turntable_wide  sees nearly the whole turntable from further away;
                       picks that start here take longer

Red and blue are related in two different ways:
  * The platforms are mirrored, so their views are too (_mirror).
  * The turntable is rotated by 180 degrees (it turns the same way for both
    teams), so view_turntable is the same joints with q1 - pi. A mirrored one
    would look downstream, at blocks that have already gone past.
view_turntable_wide looks straight across the centre, so mirroring is fine.

Every preset passes barrier.is_safe, and so do the straight joint-space paths
between them (offline/test_poses.py).
"""
import numpy as np


# --------------------------------------------
#           Joint configurations
# --------------------------------------------
def _mirror(q):
    """The other team's configuration for something mirrored in y."""
    return (-q[0], q[1], -q[2], q[3], -q[4], q[5], np.pi / 2 - q[6])


_RED_MIRRORED_VIEWS = {
    "view_static": (-0.21520594, -0.30688935, -0.19930598, -1.28539183, 0.05395677, 1.24108361, 0.39631867),
    "view_scoring": (0.19618931, 0.00074831, 0.31014925, -1.39965878, -0.04534331, 1.48163603, 1.28585279),
    "view_turntable_wide": (0.30621596, -0.91180554, 0.78959860, -2.10172291, 1.09689104, 2.07812228, 0.10243259),
}

# From offline/compute_poses.py. The dynamic pick starts here: the camera sees
# the reachable sector and the 70 degrees upstream of it (every sampled block
# position in sim).
TURNTABLE_VIEW = {
    "red": np.array([0.95454, -0.26168, 0.38414, -2.17022, 0.98533, 2.34204, 2.58271]),
    "blue": np.array([-2.18705, -0.26168, 0.38414, -2.17022, 0.98533, 2.34204, 2.58271]),
}

# IK seed for hover/grasp poses over the reachable sector (top-down, 0.30 m
# above the middle of the sector). Not a stop on the way, only a seed.
TURNTABLE_HOVER_SEED = {
    "red": np.array([1.38685, 0.73171, 0.29986, -1.08775, -0.20371, 1.79235, 2.44377]),
    "blue": np.array([-1.75474, 0.73171, 0.29986, -1.08775, -0.20371, 1.79235, 2.44377]),
}

# Base-frame point a caught block is carried to when the lift stopped below
# dynamic.HANDOVER_MIN_Z. Normally a catch is handed over where the lift ended.
DYNAMIC_POST_XYZ = {
    "red": np.array([0.35, 0.45, 0.45]),
    "blue": np.array([0.35, -0.45, 0.45]),
}

_VIEW_PRESETS = {
    "red": {name: np.array(q) for name, q in _RED_MIRRORED_VIEWS.items()},
    "blue": {name: np.array(_mirror(q)) for name, q in _RED_MIRRORED_VIEWS.items()},
}
for _team in ("red", "blue"):
    _VIEW_PRESETS[_team]["view_turntable"] = TURNTABLE_VIEW[_team]


# Static-platform view for grasping.StaticGrasper (Spencer), base frame:
#   (x, y offset from the platform centre, z, outward pitch in degrees)
VIEW_STATIC_POSE = (0.588, 0.0, 0.6, 12.0)


def turntable_view(team):
    return TURNTABLE_VIEW[team].copy()


def turntable_hover_seed(team):
    return TURNTABLE_HOVER_SEED[team].copy()


def dynamic_post(team):
    return DYNAMIC_POST_XYZ[team].copy()


# --------------------------------------------
#           Utility functions
# --------------------------------------------
def translation_transform(position):
    """Homogeneous transform with this translation and no rotation."""
    T = np.eye(4)
    T[:3, 3] = position
    return T


def inverse_transform(T):
    """Inverse of a homogeneous transform."""
    R = T[:3, :3]
    p = T[:3, 3]
    res = np.eye(4)
    res[:3, :3] = R.T
    res[:3, 3] = -R.T @ p
    return res


# --------------------------------------------
#           Poses class
# --------------------------------------------
class Poses:
    """Layout and presets for one team.

    sim=True uses the Gazebo goal platform instead of the handout's:
        Poses(team, sim=bool(rospy.search_param("/use_sim_time")))
    """
    # World-layout distances, used only to initialise the base-frame centres.
    base_y = 0.990
    platform_x = 0.562
    static_platform_y = 1.159
    # The goal platform is at 0.731 in the handout and at 0.821 (0.990 - 0.169)
    # in ros/meam520_labs/worlds/final.world. Measure the real one.
    scoring_platform_y_handout = 0.731
    scoring_platform_y_sim = 0.821
    surface_z = 0.200
    platform_size_xy = (0.250, 0.250)
    turntable_radius = 0.305

    def __init__(self, team, sim=False):
        if team not in ("red", "blue"):
            raise ValueError("team must be 'red' or 'blue', got %r" % (team,))
        self.team = team
        self.sim = bool(sim)
        sign = -1 if team == "red" else 1      # red is at negative world y, blue at positive
        self.scoring_platform_y = (self.scoring_platform_y_sim if self.sim
                                   else self.scoring_platform_y_handout)

        self.T_world_base = translation_transform((0, sign * self.base_y, 0))
        self.T_base_world = inverse_transform(self.T_world_base)

        # all in the robot base frame, so they depend on the team
        self.turntable_center = np.array([0.0, -sign * self.base_y, self.surface_z])
        self.static_platform_center = np.array(
            [self.platform_x, sign * (self.static_platform_y - self.base_y), self.surface_z])
        self.scoring_platform_center = np.array(
            [self.platform_x, sign * (self.scoring_platform_y - self.base_y), self.surface_z])

        self.presets = {name: q.copy() for name, q in _VIEW_PRESETS[team].items()}

    @staticmethod
    def _apply_transform(T, value):
        """Apply a homogeneous transform to a point or pose."""
        value = np.asarray(value, dtype=float)
        if value.shape == (3,):
            return T[:3, :3] @ value + T[:3, 3]
        if value.shape in ((4,), (4, 4)):
            return T @ value
        raise ValueError("input needs to be a 3D point, a homogeneous 4D point, or a 4x4 pose")

    def to_world(self, pose_base):
        """Base-frame point or pose -> world frame."""
        return self._apply_transform(self.T_world_base, pose_base)

    def to_base(self, pose_world):
        """World-frame point or pose -> base frame."""
        return self._apply_transform(self.T_base_world, pose_world)

    def get_block_pose_base(self, T_camera_block, T_base_ee, T_ee_camera):
        """Block pose in the base frame.

        T_camera_block: from the detector; T_base_ee: forward kinematics;
        T_ee_camera: detector.get_H_ee_camera().
        """
        return (
            np.asarray(T_base_ee, dtype=float)
            @ np.asarray(T_ee_camera, dtype=float)
            @ np.asarray(T_camera_block, dtype=float)
        )

    def get_preset(self, name):
        """Joint configuration of a preset (a copy)."""
        return self.presets[name].copy()

    def view_static_transform(self, pose=None):
        """End-effector pose (base frame) of Spencer's static view, VIEW_STATIC_POSE by default."""
        x, dy, z, pitch_deg = VIEW_STATIC_POSE if pose is None else pose
        t = np.radians(pitch_deg)
        c, s = np.cos(t), np.sin(t)
        T = np.eye(4)
        T[:3, 0] = [c, 0.0, s]
        T[:3, 1] = [0.0, -1.0, 0.0]
        T[:3, 2] = [s, 0.0, -c]
        T[:3, 3] = [x, self.static_platform_center[1] + dy, z]
        return T
