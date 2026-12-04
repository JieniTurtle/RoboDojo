import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.insert_key_grasp.insertion import (
    HoleTrack, annotation_drift, axis_vertical_error, check_replay, check_resume_view,
    clear_view_offset, image_down, load_annotation, mask_component, mask_symmetry_axis, project,
    ray_on_z, terminal_pixel, validate_annotation, yaw_for_axis,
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

    def test_standoff_resume_reannotates_a_shifted_view(self):
        view = {'image_size': [640, 480], 'camera_K': np.eye(3).tolist(),
                'landmarks_xy': [[320, 200], [330, 200], [330, 230], [340, 240]]}
        shifted = {**view, 'landmarks_xy': [[320, 200], [330, 200], [330, 230], [345, 240]]}
        checkpoint = {'stage': 'standoff', 'view': view, 'annotation': None}
        check_resume_view(checkpoint, shifted)
        checkpoint.update(stage='pre_descent', annotation={'action': 'keep'})
        with self.assertRaisesRegex(RuntimeError, 'does not match'):
            check_resume_view(checkpoint, shifted)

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

    def test_uncertain_is_accepted_when_only_the_seeds_are_needed(self):
        # The mask decides the rotation, so the model may decline the end swap
        # without blocking the stage, as long as its geometry is usable.
        annotation = {'action': 'uncertain', 'key_box': [10, 10, 40, 40],
                      'hole_box': [45, 45, 60, 54], 'key_tip': [25, 12],
                      'key_anchor': [24, 30], 'hole_entry': [48, 48],
                      'hole_axis': [[48, 48], [55, 48]]}
        self.assertEqual(
            validate_annotation(annotation, (64, 64), require_action=False)[0], 'uncertain')
        with self.assertRaisesRegex(RuntimeError, 'confident'):
            validate_annotation(annotation, (64, 64), require_action=True)
        with self.assertRaisesRegex(RuntimeError, 'outside'):
            validate_annotation({**annotation, 'hole_entry': [63, 62]}, (64, 64),
                                require_action=False)

    def test_rejects_opening_annotation_hidden_behind_the_key(self):
        annotation = {'action': 'keep', 'key_box': [10, 10, 40, 40], 'hole_box': [45, 45, 60, 54],
                      'key_tip': [25, 12], 'key_anchor': [24, 30], 'hole_entry': [48, 48],
                      'hole_axis': [[48, 48], [55, 48]]}
        self.assertEqual(validate_annotation(annotation, (64, 64))[0], 'keep')
        with self.assertRaisesRegex(RuntimeError, 'behind the key'):
            validate_annotation({**annotation, 'hole_box': [15, 12, 35, 30],
                                 'hole_entry': [25, 20],
                                 'hole_axis': [[20, 20], [30, 20]]}, (64, 64))

    def test_accepts_slit_in_line_with_the_shaft(self):
        # The key enters the slit, so both share image columns. A real standoff
        # annotation (verified against the simulator slot centre to 4.8 mm) must
        # not be mistaken for the key tip in front of the opening.
        annotation = {'action': 'keep', 'key_box': [300, 140, 340, 270],
                      'key_tip': [317, 140], 'key_anchor': [317, 220],
                      'hole_box': [300, 120, 330, 140], 'hole_entry': [305, 130],
                      'hole_axis': [[305, 130], [325, 130]],
                      'base_box': [200, 0, 440, 240],
                      'base_points': [[230, 120], [410, 120]]}
        self.assertEqual(validate_annotation(annotation, (640, 480), require_base=True)[0], 'keep')
        # A tip annotation that genuinely overlaps the shaft is still rejected.
        with self.assertRaisesRegex(RuntimeError, 'behind the key'):
            validate_annotation({**annotation, 'hole_box': [305, 150, 330, 175],
                                 'hole_entry': [317, 162],
                                 'hole_axis': [[308, 162], [326, 162]]},
                                (640, 480), require_base=True)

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

    def test_clear_view_offset_moves_camera_toward_image_down(self):
        camera = np.eye(4)
        camera[2, 3] = .2
        intrinsics = np.array([[200., 0, 80], [0, 200., 60], [0, 0, 1]])
        slot = np.array([.01, 0., 0.])
        np.testing.assert_allclose(image_down(camera), [0., -1., 0.])
        before = project(slot, intrinsics, camera)
        offset, rise = clear_view_offset(camera, slot, intrinsics)
        np.testing.assert_allclose(offset, [0., -.02, 0.])
        moved = camera.copy()
        moved[:3, 3] += offset
        after = project(slot, intrinsics, moved)
        self.assertAlmostEqual(before[1] - after[1], rise)
        self.assertLess(after[1], before[1])

    def test_clear_view_offset_shrinks_before_leaving_the_image(self):
        camera = np.eye(4)
        camera[2, 3] = .2
        intrinsics = np.array([[200., 0, 80], [0, 200., 60], [0, 0, 1]])
        slot = np.array([.01, .03, 0.])
        offset, rise = clear_view_offset(camera, slot, intrinsics)
        np.testing.assert_allclose(offset, [0., -.005, 0.])
        self.assertAlmostEqual(rise, 5.)


def slot_mask(angle_deg, *, length=42, width=13, radius=9, shape=(480, 640), centre=(320, 240)):
    """A slot with one thicker round end, drawn at a known image angle."""
    mask = np.zeros(shape, np.uint8)
    angle = np.radians(angle_deg)
    direction = np.array([np.cos(angle), np.sin(angle)])
    near = np.asarray(centre) - direction * length / 2
    far = np.asarray(centre) + direction * length / 2
    cv2.line(mask, tuple(np.round(near).astype(int)), tuple(np.round(far).astype(int)), 1, width)
    cv2.circle(mask, tuple(np.round(near).astype(int)), radius, 1, -1)
    return mask > 0


class MaskAxisTests(unittest.TestCase):
    def test_recovers_known_slot_angles(self):
        for truth in (0, 15, 45, 75, 90, 120, 165):
            with self.subTest(truth=truth):
                angle, score = mask_symmetry_axis(slot_mask(truth))
                error = (angle - truth + 90) % 180 - 90
                self.assertLess(abs(error), 2.)
                self.assertGreater(score, .9)

    def test_thick_end_resolves_the_180_degree_ambiguity(self):
        mask = slot_mask(0)
        along, _ = mask_symmetry_axis(mask)
        across = (along + 90) % 180
        # The perpendicular of the reported axis must score clearly lower.
        pixels = np.column_stack(np.nonzero(mask)[::-1]).astype(float)
        centre = pixels.mean(0)
        def iou(deg):
            t = np.radians(deg); c, s = np.cos(t), np.sin(t)
            r = np.array([[c * c - s * s, 2 * c * s], [2 * c * s, s * s - c * c]])
            m = np.eye(3)[:2]; m[:2, :2] = r; m[:2, 2] = centre - r @ centre
            w = cv2.warpAffine(mask.astype(np.uint8), m, (mask.shape[1], mask.shape[0]),
                               flags=cv2.INTER_NEAREST) > 0
            return np.count_nonzero(w & mask) / np.count_nonzero(w | mask)
        self.assertGreater(iou(along), iou(across) + .05)

    def test_vertical_error_is_signed_and_wraps(self):
        self.assertAlmostEqual(axis_vertical_error(90.), 0.)
        self.assertAlmostEqual(axis_vertical_error(95.), 5.)
        self.assertAlmostEqual(axis_vertical_error(85.), -5.)
        self.assertAlmostEqual(axis_vertical_error(0.), -90.)
        self.assertAlmostEqual(axis_vertical_error(179.), 89.)

    def test_rejects_a_mask_too_small_to_resolve(self):
        mask = np.zeros((64, 64), bool)
        mask[30:32, 30:33] = True
        with self.assertRaisesRegex(RuntimeError, 'too small'):
            mask_symmetry_axis(mask)


class ReuseAnnotationTests(unittest.TestCase):
    def setUp(self):
        import json
        import tempfile
        from pathlib import Path
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.annotation = {'action': 'keep', 'key_box': [10, 10, 40, 40], 'hole_box': [45, 45, 60, 54],
                           'key_tip': [25, 12], 'key_anchor': [24, 30], 'hole_entry': [48, 48],
                           'hole_axis': [[48, 48], [55, 48]]}
        self.view = {'image_size': [640, 480], 'camera_K': np.eye(3).tolist(),
                     'landmarks_xy': [[320, 200], [330, 200], [330, 230], [340, 240]]}
        (self.folder / 'vlm_response.txt').write_text(json.dumps(self.annotation))
        (self.folder / 'pose.json').write_text(json.dumps(self.view))

    def test_loads_a_raw_vlm_response_with_its_pose(self):
        annotation, reference, origin = load_annotation(self.folder)
        self.assertEqual(annotation, self.annotation)
        self.assertEqual(reference, self.view)
        self.assertEqual(origin.name, 'vlm_response.txt')

    def test_loads_an_explicit_annotation_file(self):
        annotation, _, origin = load_annotation(self.folder / 'vlm_response.txt')
        self.assertEqual(annotation, self.annotation)
        self.assertEqual(origin, self.folder / 'vlm_response.txt')

    def test_missing_annotation_is_reported(self):
        with self.assertRaisesRegex(ValueError, 'No saved insertion annotation'):
            load_annotation(self.folder / 'absent.json')

    def test_drift_measures_the_largest_landmark_shift(self):
        shifted = {**self.view, 'landmarks_xy': [[320, 200], [330, 200], [330, 230], [352, 240]]}
        self.assertAlmostEqual(annotation_drift(self.view, self.view), 0.)
        self.assertAlmostEqual(annotation_drift(self.view, shifted), 12.)
        self.assertEqual(annotation_drift(None, shifted), None)
        other = {**self.view, 'image_size': [1280, 960]}
        self.assertEqual(annotation_drift(self.view, other), float('inf'))


if __name__ == '__main__':
    unittest.main()
