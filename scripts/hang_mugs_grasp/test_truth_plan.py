"""Scene-level feasibility for the truth-based first stage (no Isaac required).

This locks in the assumption the runtime planner relies on: for the shipped
hang_mugs layout, at least one (arm, mug) pair has both a reachable rim grasp and
at least one reachable pre-insert pose beside a rack branch.
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scripts.hang_mugs_grasp.control import grasp_orientation
from scripts.hang_mugs_grasp.perception import hang_pose_from_support

REPO = Path(__file__).resolve().parents[2]
LAYOUT = REPO / "Assets/Eval_Layout/RoboDojo/arx_x5/0/hang_mugs_0.json"
RACK_METADATA = REPO / "Assets/Object/RoboDojo/Geometry/cup_holder/00000/metadata.json"
URDF = REPO / "Assets/Robots/x5/X5A.urdf"
LOOP_IN_MUG = np.array([0.059, 0.0, 0.0145])
BASES = {"left_arm": np.array([-0.3, -0.45, 0.765]), "right_arm": np.array([0.3, -0.45, 0.765])}


def load_kinematics():
    root = ET.parse(URDF).getroot()
    origins, axes, low, high = [], [], [], []
    for name in [f"joint{i}" for i in range(1, 7)]:
        joint = root.find(f"joint[@name='{name}']")
        origin = joint.find("origin")
        matrix = np.eye(4)
        matrix[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
        matrix[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        origins.append(matrix)
        axes.append(np.fromstring(joint.find("axis").get("xyz"), sep=" "))
        low.append(float(joint.find("limit").get("lower")))
        high.append(float(joint.find("limit").get("upper")))
    low = np.asarray(low)
    high = np.asarray(high)
    # The simulated joint5 stops near +/-1.58 rad; keep a margin.
    low[4] = max(low[4], -1.45)
    high[4] = min(high[4], 1.45)
    return origins, axes, low, high


def make_fk(origins, axes, base):
    root_matrix = np.eye(4)
    root_matrix[:3, :3] = Rotation.from_quat([0, 0, 0.707, 0.707]).as_matrix()
    root_matrix[:3, 3] = base

    def fk(q):
        matrix = root_matrix.copy()
        for origin, axis, angle in zip(origins, axes, q):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            matrix = matrix @ origin @ rotation
        return matrix
    return fk


def best_ik(fk, target, orientation, low, high, trials=60, gripper_bias=0.145):
    wrist = np.asarray(target, float) - np.asarray(orientation, float)[:, 0] * gripper_bias

    def residual(q):
        actual = fk(q)
        return np.r_[actual[:3, 3] - wrist,
                     0.2 * Rotation.from_matrix(np.asarray(orientation) @ actual[:3, :3].T).as_rotvec()]

    rng = np.random.default_rng(2026)
    best = np.inf
    for _ in range(trials):
        solution = least_squares(residual, rng.uniform(low, high), bounds=(low, high), max_nfev=200)
        best = min(best, float(np.linalg.norm(residual(solution.x))))
        if best < 1e-4:
            break
    return best


def load_supports():
    layout = json.loads(LAYOUT.read_text())
    rack = layout["Geometry"]["cup_holder"][0]
    quaternion = rack["default_ori"]
    rack_matrix = np.eye(4)
    rack_matrix[:3, :3] = Rotation.from_quat([quaternion[1], quaternion[2], quaternion[3], quaternion[0]]).as_matrix()
    rack_matrix[:3, 3] = np.asarray(rack["default_pos"], float)
    frames = json.loads(RACK_METADATA.read_text())["passive"]["functional"]["handle_support_point"]["frame"]
    supports = []
    for frame in frames:
        local = np.eye(4)
        local[:3, 3] = np.asarray(frame[:3], float)
        local[:3, :3] = Rotation.from_quat([frame[4], frame[5], frame[6], frame[3]]).as_matrix()
        supports.append(rack_matrix @ local)
    return layout, supports


class TruthPlanFeasibilityTest(unittest.TestCase):
    def test_some_arm_can_grasp_a_mug_and_reach_a_branch(self):
        origins, axes, low, high = load_kinematics()
        layout, supports = load_supports()
        self.assertEqual(len(supports), 6)
        feasible = []
        for arm, base in BASES.items():
            fk = make_fk(origins, axes, base)
            for mug in layout["Rigid"]["mug"]:
                position = np.asarray(mug["default_pos"], float)
                quaternion = np.asarray(mug["default_ori"], float)
                yaw = 2 * np.arctan2(quaternion[3], quaternion[0])
                handle = np.array([np.cos(yaw), np.sin(yaw)])
                centre = position[:2] - 0.044 * handle
                radial = np.array([-handle[1], handle[0]])
                tip = np.array([centre[0], centre[1], 0.834 - 0.020])
                orientation = grasp_orientation(radial)
                if best_ik(fk, tip, orientation, low, high) >= 1e-3:
                    continue
                grasp_matrix = np.eye(4)
                grasp_matrix[:3, :3] = orientation
                grasp_matrix[:3, 3] = tip
                mug_matrix = np.eye(4)
                mug_matrix[:3, :3] = Rotation.from_quat(
                    [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]).as_matrix()
                mug_matrix[:3, 3] = position
                mug_in_tip = np.linalg.inv(grasp_matrix) @ mug_matrix
                placed = False
                for support in supports:
                    for direction in (support[:3, 2], -support[:3, 2], support[:3, 0], -support[:3, 0]):
                        mug_target = hang_pose_from_support(support, LOOP_IN_MUG, direction, 0.09)
                        tip_target = mug_target @ np.linalg.inv(mug_in_tip)
                        if best_ik(fk, tip_target[:3, 3], tip_target[:3, :3], low, high, trials=30) < 1e-3:
                            placed = True
                            break
                    if placed:
                        break
                if placed:
                    feasible.append((arm, mug["label"]))
        self.assertTrue(feasible, "no arm/mug can both grasp a mug and reach a branch")
        print("\nfeasible arm/mug pairs:", feasible)


if __name__ == "__main__":
    unittest.main()
