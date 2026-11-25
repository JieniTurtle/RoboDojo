"""Offline checks for wrist-camera aiming with an offset camera mount."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.insert_key_grasp.handover import wrist_aim_orientation


class WristAimTests(unittest.TestCase):
    def setUp(self):
        self.reference = np.diag([-1., 1., -1.])
        self.mount = np.eye(4)
        self.mount[:3, :3] = Rotation.from_euler('y', -75, degrees=True).as_matrix()
        self.mount[:3, 3] = [-.10, .025, .04]
        self.donor = np.array([-.015, -.20, .9815])

    def test_offset_camera_centres_donor_through_raised_approach(self):
        staging = np.array([.22, -.20, 1.05])
        pregrasp = np.array([.1317, -.2092, .9618])
        for fraction in np.linspace(0, 1, 15):
            with self.subTest(fraction=fraction):
                receiver = staging + fraction*(pregrasp-staging)
                orientation = wrist_aim_orientation(
                    receiver, self.donor, self.reference, self.mount)
                camera_origin = receiver + orientation @ self.mount[:3, 3]
                camera_rotation = orientation @ self.mount[:3, :3]
                camera_point = camera_rotation.T @ (self.donor-camera_origin)
                np.testing.assert_allclose(camera_point[:2], 0., atol=1e-12)
                self.assertLess(camera_point[2], -.01)
                np.testing.assert_allclose(orientation.T @ orientation, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(orientation), 1.)

    def test_already_aimed_pose_preserves_roll(self):
        receiver = np.array([.22, -.20, 1.05])
        camera_direction = self.mount[:3, 3] - .3*self.mount[:3, 2]
        donor = receiver + self.reference @ camera_direction
        orientation = wrist_aim_orientation(receiver, donor, self.reference, self.mount)
        np.testing.assert_allclose(orientation, self.reference, atol=1e-12)

    def test_rejects_insufficient_tool_clearance(self):
        with self.assertRaisesRegex(RuntimeError, 'tool clearance'):
            wrist_aim_orientation(self.donor+[.08, 0., 0.], self.donor,
                                  self.reference, self.mount)

    def test_rejects_target_inside_camera_offset(self):
        mount = np.eye(4)
        mount[:3, 3] = [.2, 0., 0.]
        with self.assertRaisesRegex(RuntimeError, 'too close'):
            wrist_aim_orientation([.1, 0., 0.], np.zeros(3), self.reference, mount)

    def test_rejects_target_behind_camera(self):
        mount = np.eye(4)
        mount[:3, 3] = [0., 0., -.2]
        with self.assertRaisesRegex(RuntimeError, 'behind'):
            wrist_aim_orientation([.1, 0., 0.], np.zeros(3), self.reference, mount)


if __name__ == '__main__':
    unittest.main()
