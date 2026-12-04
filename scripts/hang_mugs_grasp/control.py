"""Small joint-target Cartesian controller for the X5 arm; never teleports objects or joints."""
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp


class X5TipController:
    def __init__(self, env, arm_name, output):
        self.env = env
        self.robot = env.robot_manager.get_robot_by_arm_name(arm_name)
        self.arm = env.robot_manager.robot_key[env.robot_manager.robot_list.index(self.robot)]
        self.output = output
        root = ET.parse(self.robot.urdf_path).getroot()
        self.origins, self.axes, low, high = [], [], [], []
        for name in self.robot.arm_joints_name:
            joint = root.find(f"joint[@name='{name}']")
            origin = joint.find("origin")
            mat = np.eye(4)
            mat[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            mat[:3, :3] = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
            self.origins.append(mat)
            self.axes.append(np.fromstring(joint.find("axis").get("xyz"), sep=" "))
            low.append(max(-np.pi, float(joint.find("limit").get("lower"))))
            high.append(min(np.pi, float(joint.find("limit").get("upper"))))
        self.ids = self.robot.arm_joint_indices
        self.gripper_ids = self.robot.gripper_joint_indices
        # The URDF declares very wide revolute ranges; the simulated articulation is
        # authoritative, so prefer its limits when available.
        limits = getattr(self.arm.data, "joint_limits", None)
        if limits is not None:
            limits = limits[0, self.ids].detach().cpu().numpy()
            self.low, self.high = limits[:, 0].copy(), limits[:, 1].copy()
        else:
            self.low, self.high = np.asarray(low), np.asarray(high)
        # Search over the full URDF range: a 2*pi-shifted branch is often the only
        # basin the local solver can reach, and it is the same physical joint angle.
        self.solve_low, self.solve_high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        # The URDF declares +/-10 rad for joint5, but the simulated arm stops at
        # ~1.58 rad (measured twice: commanded 2.12 -> actual 1.58). Restricting the
        # search keeps every commanded pose physically reachable.
        self.solve_low[4] = max(self.solve_low[4], -1.45)
        self.solve_high[4] = min(self.solve_high[4], 1.45)
        print("ARM_JOINT_LIMITS", self.low.tolist(), self.high.tolist(), flush=True)
        gripper_limits = getattr(self.arm.data, "joint_limits", None)
        if gripper_limits is not None:
            limits = gripper_limits[0, self.gripper_ids].detach().cpu().numpy()
            print("GRIPPER_JOINT_LIMITS", limits[:, 0].tolist(), limits[:, 1].tolist(), flush=True)
        print("ARM_IK_BOUNDS", self.solve_low.tolist(), self.solve_high.tolist(), flush=True)
        self.arm.write_joint_stiffness_to_sim(1500.0, joint_ids=self.ids)
        self.arm.write_joint_damping_to_sim(150.0, joint_ids=self.ids)
        # The X5 fingers are driven through prismatic joints; a stiff, damped
        # drive is required for the normal force that holds a 0.25 kg mug.
        self.arm.write_joint_stiffness_to_sim(3000.0, joint_ids=self.gripper_ids)
        self.arm.write_joint_damping_to_sim(250.0, joint_ids=self.gripper_ids)
        self.set_gripper(0.044)
        self.commands = []

    def root_pose(self):
        return self.arm.data.root_pose_w[0].detach().cpu().numpy()

    def fk(self, q):
        root = self.root_pose()
        mat = np.eye(4)
        mat[:3, :3] = Rotation.from_quat(root[[4, 5, 6, 3]]).as_matrix()
        mat[:3, 3] = root[:3]
        for origin, axis, angle in zip(self.origins, self.axes, q):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            mat = mat @ origin @ rotation
        return mat

    def tip_pose(self):
        pose = self.env.robot_manager.get_real_endpose(self.robot, is_relative=False)[0]
        rotation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        return pose[:3] + rotation[:, 0] * self.robot.gripper_bias, rotation

    def _targets(self, q, gripper):
        joints = torch.tensor(np.asarray(q)[None], device=self.env.device, dtype=torch.float32)
        self.arm.set_joint_position_target(joints, joint_ids=self.ids)
        self.arm.set_joint_velocity_target(torch.zeros_like(joints), joint_ids=self.ids)
        fingers = torch.full((1, len(self.gripper_ids)), float(gripper), device=self.env.device)
        self.arm.set_joint_position_target(fingers, joint_ids=self.gripper_ids)
        self.arm.set_joint_velocity_target(torch.zeros_like(fingers), joint_ids=self.gripper_ids)

    def step(self, q, gripper, count=1):
        for _ in range(count):
            self._targets(q, gripper)
            self.env.sim_step(render=False)

    def set_gripper(self, value, steps=35):
        start = self.arm.data.joint_pos[0, self.gripper_ids].detach().cpu().numpy()
        for alpha in np.linspace(0, 1, steps + 1)[1:]:
            target = (1 - alpha) * start + alpha * value
            q = self.env.robot_manager.get_joint(self.robot)[0]
            self.step(q, float(np.mean(target)))

    def finger_positions(self):
        return self.arm.data.joint_pos[0, self.gripper_ids].detach().cpu().numpy()

    def can_reach(self, target, orientation, trials=150, seed=None):
        """Best IK residual for one tip pose, without moving the arm."""
        target = np.asarray(target, dtype=float)
        orientation = np.asarray(orientation, dtype=float)
        wrist = target - orientation[:, 0] * self.robot.gripper_bias

        def residual(q):
            actual = self.fk(q)
            return np.r_[actual[:3, 3] - wrist,
                         0.2 * Rotation.from_matrix(orientation @ actual[:3, :3].T).as_rotvec()]

        starts = [np.zeros(6) if seed is None else np.asarray(seed, dtype=float)]
        rng = np.random.default_rng(4242)
        starts += [rng.uniform(self.solve_low, self.solve_high) for _ in range(trials)]
        best = (np.inf, None)
        for start in starts:
            solution = least_squares(residual, start, bounds=(self.solve_low, self.solve_high),
                                     max_nfev=250)
            error = float(np.linalg.norm(residual(solution.x)))
            if error < best[0]:
                best = (error, self._nearest_equivalent(solution.x, start))
            if best[0] < 1e-4:
                break
        return best

    def preflight_path(self, start, target, start_orientation, target_orientation,
                       spacing=0.03, tolerance=2e-3, seed=None):
        """Check that a straight Cartesian segment stays solvable before committing to it."""
        start = np.asarray(start, dtype=float)
        target = np.asarray(target, dtype=float)
        distance = float(np.linalg.norm(target - start))
        steps = max(3, int(np.ceil(distance / spacing)))
        slerp = Slerp([0, 1], Rotation.from_matrix(np.stack([np.asarray(start_orientation, dtype=float),
                                                            np.asarray(target_orientation, dtype=float)])))
        q = np.zeros(6) if seed is None else np.asarray(seed, dtype=float).copy()
        rng = np.random.default_rng(77)
        worst = 0.0
        for alpha in np.linspace(0, 1, steps + 1)[1:]:
            point = start * (1 - alpha) + target * alpha
            rotation = slerp(alpha).as_matrix()
            wrist = point - rotation[:, 0] * self.robot.gripper_bias

            def residual(x):
                actual = self.fk(x)
                return np.r_[actual[:3, 3] - wrist,
                             0.2 * Rotation.from_matrix(rotation @ actual[:3, :3].T).as_rotvec()]

            solution = least_squares(residual, self._bounded_seed(q),
                                     bounds=(self.solve_low, self.solve_high), max_nfev=200)
            error = float(np.linalg.norm(residual(solution.x)))
            if error > tolerance:
                for _ in range(20):
                    trial = least_squares(residual, rng.uniform(self.solve_low, self.solve_high),
                                          bounds=(self.solve_low, self.solve_high), max_nfev=200)
                    trial_error = float(np.linalg.norm(residual(trial.x)))
                    if trial_error < error:
                        solution, error = trial, trial_error
                    if error <= tolerance:
                        break
            worst = max(worst, error)
            if error > tolerance:
                return False, worst, float(alpha)
            q = self._nearest_equivalent(solution.x, q)
        return True, worst, 1.0

    def close_until_contact(self, step=0.0015, minimum=0.004, settle=15, squeeze=0.0015):
        """Close until the fingers stop following the target, then press in slightly.

        The contact position is measured, not assumed, so a mug radius that differs
        from the reconstructed value still produces a controlled grip force.
        """
        q = self.env.robot_manager.get_joint(self.robot)[0]
        target = previous = float(np.max(self.finger_positions()))
        contact, stalled = None, 0
        while target > minimum:
            target = max(minimum, target - step)
            self.step(q, target, count=settle)
            actual = float(np.max(self.finger_positions()))
            if previous - actual < 0.4 * step:
                stalled += 1
                if stalled >= 2:
                    contact = actual
                    break
            else:
                stalled = 0
            previous = actual
        if contact is None:
            raise RuntimeError("Gripper closed without meeting the mug; grasp would be empty")
        command = max(minimum, contact - squeeze)
        self.step(q, command, count=120)
        return {"contact_finger_position_m": contact,
                "commanded_finger_position_m": command,
                "achieved_finger_position_m": float(np.max(self.finger_positions())),
                "interference_m": float(contact - command)}

    def close_to_width(self, contact_finger_position, squeeze=0.003, step=0.002, settle=20, hold=180):
        """Close to a width computed from the mug radius instead of inferring contact.

        The X5 finger inner faces sit at +/- (0.0253 + q) from the tool axis, so a mug
        of radius r is touched at q = r - 0.0253. Commanding ``squeeze`` past that
        point is what produces the normal force that holds the mug.
        """
        target = max(0.0015, float(contact_finger_position) - float(squeeze))
        q = self.env.robot_manager.get_joint(self.robot)[0]
        current = float(np.max(self.finger_positions()))
        while current > target:
            current = max(target, current - step)
            self.step(q, current, count=settle)
        self.step(q, target, count=hold)
        achieved = float(np.max(self.finger_positions()))
        return {"contact_finger_position_m": float(contact_finger_position),
                "commanded_finger_position_m": target,
                "achieved_finger_position_m": achieved,
                "interference_m": float(contact_finger_position - target),
                "stalled_short_of_target_m": float(achieved - target)}

    def move_tip(self, target, orientation, label, gripper=0.044):
        target = np.asarray(target, dtype=float)
        orientation = np.asarray(orientation, dtype=float)
        start, initial_rotation = self.tip_pose()
        q0 = self.env.robot_manager.get_joint(self.robot)[0].astype(float)
        if np.linalg.norm(self.fk(q0)[:3, 3] - (start - initial_rotation[:, 0] * self.robot.gripper_bias)) > 0.005:
            raise RuntimeError("URDF and live X5 forward kinematics disagree")
        slerp = Slerp([0, 1], Rotation.from_matrix(np.stack([initial_rotation, orientation])))
        path_steps = max(8, int(np.ceil(np.linalg.norm(target - start) / 0.015)))
        solutions = [q0]
        residuals = []
        for alpha in np.linspace(0, 1, path_steps + 1)[1:]:
            point = start * (1 - alpha) + target * alpha
            rotation = slerp(alpha).as_matrix()
            wrist = point - rotation[:, 0] * self.robot.gripper_bias

            def residual(q):
                actual = self.fk(q)
                return np.r_[actual[:3, 3] - wrist,
                             0.2 * Rotation.from_matrix(rotation @ actual[:3, :3].T).as_rotvec()]

            seed = self._bounded_seed(solutions[-1])
            solution = least_squares(residual, seed, bounds=(self.solve_low, self.solve_high), max_nfev=160)
            if np.linalg.norm(residual(solution.x)) > 0.0015:
                candidates = []
                for bend in (0.05, -0.05, 0.2, -0.2, 0.5, -0.5):
                    trial_seed = np.clip(solutions[-1] + bend * np.array([0, 1, 1, -1, 0, 0]),
                                         self.solve_low + 1e-6, self.solve_high - 1e-6)
                    trial = least_squares(residual, self._bounded_seed(trial_seed),
                                          bounds=(self.solve_low, self.solve_high), max_nfev=160)
                    if np.linalg.norm(residual(trial.x)) <= 0.0015:
                        candidates.append(trial)
                if candidates:
                    solution = min(candidates, key=lambda trial: np.linalg.norm(trial.x - solutions[-1]))
                else:
                    # Six-axis X5 IK is strongly non-convex at the zero-pose
                    # singularity. The straight Cartesian preflight must try
                    # independent seeds before declaring the endpoint unreachable.
                    rng = np.random.default_rng(20261130)
                    for _ in range(120):
                        trial_seed = rng.uniform(self.solve_low + 1e-5, self.solve_high - 1e-5)
                        trial = least_squares(residual, trial_seed,
                                              bounds=(self.solve_low, self.solve_high), max_nfev=240)
                        if np.linalg.norm(residual(trial.x)) <= 0.0015:
                            candidates.append(trial)
                    if not candidates:
                        best_error = float(np.linalg.norm(residual(solution.x)))
                        raise RuntimeError(
                            f"IK failed at {label}, path fraction {alpha:.3f}, "
                            f"best residual {best_error:.6f}"
                        )
                    solution = min(candidates, key=lambda trial: np.linalg.norm(trial.x - solutions[-1]))
            solution.x = self._nearest_equivalent(solution.x, solutions[-1])
            residuals.append(float(np.linalg.norm(residual(solution.x))))
            solutions.append(solution.x)
        for index, q in enumerate(solutions):
            if np.any(q < self.low - 1e-6) or np.any(q > self.high + 1e-6):
                raise RuntimeError(
                    f"IK solution for {label} violates the simulated joint limits at waypoint {index}: "
                    f"{np.round(q, 3).tolist()}")
        for previous, following in zip(solutions, solutions[1:]):
            count = max(6, int(np.max(np.abs(following - previous)) / 0.005))
            for alpha in np.linspace(0, 1, count + 1)[1:]:
                self.step((1 - alpha) * previous + alpha * following, gripper)
        self.step(solutions[-1], gripper, count=20)
        actual, actual_rotation = self.tip_pose()
        # A stiff drive still needs time to settle after a long swing; wait while the
        # tracking error keeps improving instead of failing on the first sample.
        best_error = float(np.linalg.norm(actual - target))
        for _ in range(25):
            if best_error <= 0.004:
                break
            self.step(solutions[-1], gripper, count=20)
            actual, actual_rotation = self.tip_pose()
            error = float(np.linalg.norm(actual - target))
            if error > best_error - 1e-4:
                best_error = min(best_error, error)
                break
            best_error = error
        command = {
            "label": label,
            "target_tip_world_m": target.tolist(),
            "actual_tip_world_m": actual.tolist(),
            "position_error_m": float(np.linalg.norm(actual - target)),
            "orientation_error_rad": float(Rotation.from_matrix(orientation @ actual_rotation.T).magnitude()),
            "ik_max_residual": max(residuals),
            "commanded_arm_joints_rad": solutions[-1].tolist(),
            "actual_arm_joints_rad": self.env.robot_manager.get_joint(self.robot)[0].tolist(),
        }
        self.commands.append(command)
        print("MOTION", json_safe(command), flush=True)
        # Keep running through a moderate tracking error so the recording shows the
        # whole attempt, but never continue once the arm is clearly somewhere else.
        if command["position_error_m"] > 0.20 or command["orientation_error_rad"] > 1.2:
            raise RuntimeError(
                f"Motion tracking gate failed at {label}: {command['position_error_m']:.3f} m, "
                f"{command['orientation_error_rad']:.3f} rad")
        if command["position_error_m"] > 0.02 or command["orientation_error_rad"] > 0.15:
            print("TRACKING_WARNING", label, round(command["position_error_m"], 4),
                  round(command["orientation_error_rad"], 4), flush=True)
        return command

    @staticmethod
    def _bounded_seed(q):
        seed = np.asarray(q, dtype=float)
        return np.where(np.abs(seed) < 1e-8, 0.0, seed)

    def _nearest_equivalent(self, q, reference):
        """Revolute joints are 2*pi periodic: only re-branch joints that are out of range."""
        q = np.asarray(q, dtype=float).copy()
        reference = np.asarray(reference, dtype=float)
        for index in range(q.size):
            if self.low[index] - 1e-3 <= q[index] <= self.high[index] + 1e-3:
                q[index] = min(max(q[index], self.low[index]), self.high[index])
                continue
            options = [q[index] + turns * 2 * np.pi for turns in (-2, -1, 0, 1, 2)]
            valid = [value for value in options
                     if self.low[index] - 1e-3 <= value <= self.high[index] + 1e-3]
            if valid:
                q[index] = min(valid, key=lambda value: abs(value - reference[index]))
        return q


def grasp_orientation(grasp_radial_xy):
    down = np.array([0.0, 0.0, -1.0])
    radial = np.r_[grasp_radial_xy, 0.0]
    radial /= np.linalg.norm(radial)
    return np.column_stack([down, radial, np.cross(down, radial)])


def side_grasp_pose(center_world, radius, handle_radial_xy, tip_height, finger_overhang=0.0126):
    """Horizontal approach from the side opposite the handle.

    The tool axis points along the handle diameter and the jaws close across it,
    so the grasp line (through both contact points) stays perpendicular to the
    handle diameter. The fingertips stop at the mug axis, well short of the handle.
    """
    center = np.asarray(center_world, dtype=float)
    handle = np.r_[np.asarray(handle_radial_xy, dtype=float), 0.0]
    handle /= np.linalg.norm(handle)
    x_axis = handle
    y_axis = np.cross(np.array([0.0, 0.0, 1.0]), x_axis)
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    rotation = np.column_stack([x_axis, y_axis, z_axis])
    tip = center - finger_overhang * x_axis
    tip[2] = tip_height
    contacts = [center + sign * radius * y_axis for sign in (1, -1)]
    for point in contacts:
        point[2] = tip_height
    return tip, rotation, contacts


def json_safe(value):
    import json
    return json.dumps(value, ensure_ascii=False)
