import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.insert_key_grasp.insertion import (
    HoleTrack, check_replay, mask_component, project, ray_on_z, terminal_pixel, validate_annotation, yaw_for_axis,
)


class InsertionTests(unittest.TestCase):
    def hole_tracker(self):
        mask = np.zeros((120, 160), bool)
        mask[54:66, 65:95] = True
        camera = np.eye(4)
        camera[2, 3] = .2
        intrinsics = np.array([[200., 0, 80], [0, 200., 60], [0, 0, 1]])
        tracker = HoleTrack(mask, np.zeros_like(mask), [72, 60], [[72, 60], [90, 60]],
                            intrinsics, camera, 0.)
        return tracker, mask, camera

    def test_partial_occlusion_does_not_shift_entry_to_visible_centroid(self):
        tracker, mask, camera = self.hole_tracker()
        key = np.zeros_like(mask)
        key[:, :81] = True
        before = tracker.world.copy()
        record = tracker.update(mask & ~key, key, camera)
        self.assertEqual(record['mode'], 'partial_verified')
        np.testing.assert_array_equal(tracker.world, before)
        np.testing.assert_allclose(record['hole_xy'], [72, 60])

    def test_camera_motion_reprojects_entry_and_reference_contour(self):
        tracker, mask, camera = self.hole_tracker()
        camera[0, 3] += .005
        observed = np.zeros_like(mask)
        observed[54:66, 60:90] = True
        record = tracker.update(observed, np.zeros_like(mask), camera)
        self.assertTrue(record['usable'])
        np.testing.assert_allclose(record['hole_xy'], [67, 60])

    def test_missing_hole_requires_actual_key_occlusion_and_has_budget(self):
        tracker, mask, camera = self.hole_tracker()
        empty = np.zeros_like(mask)
        self.assertFalse(tracker.update(empty, empty, camera)['usable'])
        for _ in range(20):
            record = tracker.update(empty, mask, camera)
            self.assertTrue(record['usable'])
        self.assertFalse(tracker.update(empty, mask, camera)['usable'])
        self.assertTrue(tracker.update(mask, empty, camera)['usable'])

    def test_displaced_visible_hole_is_rejected(self):
        tracker, mask, camera = self.hole_tracker()
        shifted = np.roll(mask, 12, axis=1)
        self.assertFalse(tracker.update(shifted, np.zeros_like(mask), camera)['usable'])

    def test_replay_rejects_shifted_wrist_view(self):
        view = {'image_size': [640, 480], 'camera_K': np.eye(3).tolist(),
                'landmarks_xy': [[320, 200], [330, 200], [330, 230], [340, 240]]}
        check_replay(view, view)
        shifted = {**view, 'landmarks_xy': [[320, 200], [330, 200], [330, 230], [345, 240]]}
        with self.assertRaisesRegex(RuntimeError, 'does not match'):
            check_replay(view, shifted)

    def test_lifted_tip_and_hole_can_align_without_pixel_overlap(self):
        intrinsics = np.array([[400, 0, 320], [0, 400, 240], [0, 0, 1.]])
        camera = np.eye(4)
        camera[:3, :3] = Rotation.from_euler('x', 20, degrees=True).as_matrix()
        camera[:3, 3] = [.03, 0, .25]
        tip = np.array([0., 0., .045])
        hole = np.zeros(3)
        tip_px, hole_px = (project(point, intrinsics, camera) for point in (tip, hole))
        self.assertGreater(np.linalg.norm(tip_px - hole_px), 10)
        np.testing.assert_allclose(ray_on_z(tip_px, intrinsics, camera, tip[2])[:2],
                                   ray_on_z(hole_px, intrinsics, camera, hole[2])[:2], atol=1e-10)

    def test_ray_rejects_planes_behind_camera(self):
        with self.assertRaisesRegex(RuntimeError, 'behind'):
            ray_on_z([0, 0], np.eye(3), np.eye(4), 1.)

    def test_align_and_flip_for_asymmetric_slit(self):
        key_axis = [1., 0., 0.]
        slit_axis = [-np.sqrt(3) / 2, -.5, 0.]
        self.assertAlmostEqual(yaw_for_axis(key_axis, slit_axis, 'align'), np.pi / 6)
        self.assertAlmostEqual(yaw_for_axis(key_axis, slit_axis, 'flip'), -5 * np.pi / 6)
        with self.assertRaisesRegex(RuntimeError, 'disagrees'):
            yaw_for_axis(key_axis, slit_axis, 'keep')

    def test_rejects_uncertain_and_out_of_box_vlm_points(self):
        annotation = {'action': 'keep', 'key_box': [10, 10, 40, 40], 'hole_box': [45, 45, 60, 54],
                      'key_tip': [25, 12], 'key_anchor': [24, 30], 'hole_entry': [48, 48],
                      'hole_axis': [[48, 48], [55, 48]]}
        self.assertEqual(validate_annotation(annotation, (64, 64))[0], 'keep')
        with self.assertRaisesRegex(RuntimeError, 'outside'):
            validate_annotation({**annotation, 'hole_entry': [63, 62]}, (64, 64))
        with self.assertRaisesRegex(RuntimeError, 'confident'):
            validate_annotation({'action': 'uncertain'}, (64, 64))

    def test_tip_requires_mask_support_at_the_free_end(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[9:34, 24:29] = True
        mask[20:52, 40:54] = True
        pixels = mask_component(mask, [26, 31], 3, 10, 150)
        self.assertTrue((pixels[:, 0] <= 28).all())
        np.testing.assert_allclose(terminal_pixel(pixels, np.array([26, 10]), np.array([26, 31])),
                                   [26, 9.5])
        with self.assertRaisesRegex(RuntimeError, 'lost'):
            terminal_pixel(pixels, np.array([26, 48]), np.array([26, 31]))

    def test_rejects_oversized_or_remote_opening_mask(self):
        mask = np.zeros((64, 64), dtype=bool)
        mask[4:40, 4:40] = True
        mask[52:55, 52:56] = True
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            mask_component(mask, [15, 15], 5, 4, 80)


if __name__ == '__main__':
    unittest.main()
