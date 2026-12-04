import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.insert_key_grasp.insertion import project, validate_annotation
from scripts.insert_key_grasp.insertion_base import (
    HOLE_INVISIBLE_BUDGET, BaseTrack, fit_base_outline, fit_base_transform, transform_points,
)
from scripts.insert_key_grasp.insertion_vlm_deepseek import annotate


class BaseTrackingTests(unittest.TestCase):
    def scene(self):
        rng = np.random.default_rng(42)
        rgb = rng.integers(30, 230, (180, 240, 3), dtype=np.uint8)
        rgb = cv2.GaussianBlur(rgb, (3, 3), 0)
        base = np.zeros((180, 240), np.uint8)
        cv2.ellipse(base, (120, 90), (85, 65), 0, 0, 360, 1, -1)
        rgb[base == 0] = 20
        hole = np.zeros_like(base, bool)
        hole[85:95, 110:135] = True
        rgb[hole] = 0
        camera = np.eye(4)
        camera[2, 3] = .2
        intrinsics = np.array([[300., 0, 120], [0, 300., 90], [0, 0, 1]])
        tracker = BaseTrack(rgb, base > 0, hole, np.zeros_like(hole), [115, 90], [[115, 90], [130, 90]],
                            [[65, 65], [175, 115]], intrinsics, camera, 0.)
        return tracker, rgb, base > 0, hole, camera

    def test_occluded_hole_is_located_from_visible_base(self):
        tracker, rgb, base, hole, camera = self.scene()
        key = np.zeros_like(hole)
        key[75:105, 100:145] = True
        rgb[key] = 0
        record = tracker.update(rgb, base & ~key, hole & ~key, key, camera)
        self.assertEqual(record['mode'], 'base_verified')
        self.assertTrue(record['hole_occluded'])
        self.assertGreaterEqual(record['feature_count'], 8)
        np.testing.assert_allclose(record['hole_xy'], [115, 90], atol=.5)

    def test_translation_reprojects_hole_without_centroid_bias(self):
        tracker, rgb, base, hole, camera = self.scene()
        camera[0, 3] += .004
        homography = np.array([[1., 0, -6], [0, 1, 0], [0, 0, 1]])
        def warp(value):
            return cv2.warpPerspective(value.astype(np.uint8), homography, (240, 180))
        record = tracker.update(warp(rgb), warp(base) > 0, warp(hole) > 0, np.zeros_like(hole), camera)
        np.testing.assert_allclose(record['hole_xy'], [109, 90], atol=.5)
        np.testing.assert_allclose(record['hole_world'], tracker.initial_world, atol=.0005)

    def test_camera_tilt_uses_projective_not_two_point_translation(self):
        tracker, rgb, base, hole, camera = self.scene()
        tilted = camera.copy()
        tilted[:3, :3] = Rotation.from_euler('y', 3, degrees=True).as_matrix()
        corners = np.array([[-.06, -.04, 0], [.06, -.04, 0], [.06, .04, 0], [-.06, .04, 0]])
        source = np.array([project(point, tracker.intrinsics, camera) for point in corners], np.float32)
        target = np.array([project(point, tracker.intrinsics, tilted) for point in corners], np.float32)
        homography = cv2.getPerspectiveTransform(source, target)
        def warp(value):
            return cv2.warpPerspective(value.astype(np.uint8), homography, (240, 180))
        record = tracker.update(warp(rgb), warp(base) > 0, warp(hole) > 0, np.zeros_like(hole), tilted)
        np.testing.assert_allclose(record['hole_xy'], transform_points([[115, 90]], homography)[0], atol=.5)

    def test_missing_base_stops_even_with_known_camera_pose(self):
        tracker, rgb, base, hole, camera = self.scene()
        with self.assertRaisesRegex(RuntimeError, 'visible base'):
            tracker.update(rgb, np.zeros_like(base), hole, np.zeros_like(hole), camera)

    def test_hidden_base_is_not_a_valid_prediction(self):
        tracker, rgb, base, hole, camera = self.scene()
        with self.assertRaisesRegex(RuntimeError, 'visible base'):
            tracker.update(rgb, base, hole, np.ones_like(hole), camera)

    def test_texture_loss_uses_visible_outline_not_blind_prediction(self):
        tracker, rgb, base, hole, camera = self.scene()
        tracker.outline_only = True
        key = np.zeros_like(hole)
        key[75:105, 100:145] = True
        record = tracker.update(np.zeros_like(rgb), base & ~key, hole & ~key, key, camera)
        self.assertEqual(record['method'], 'calibrated_outline')
        self.assertEqual(record['feature_count'], 0)
        self.assertGreater(record['outline_support_count'], 80)
        np.testing.assert_allclose(record['hole_xy'], [115, 90], atol=.1)

    def test_outline_observation_corrects_small_camera_prediction_error(self):
        tracker, rgb, base, hole, camera = self.scene()
        tracker.outline_only = True
        record = tracker.update(rgb, np.roll(base, 2, axis=1), np.roll(hole, 2, axis=1),
                                np.zeros_like(hole), camera)
        np.testing.assert_allclose(record['hole_xy'], [117, 90], atol=.1)

    def test_bad_texture_geometry_requires_independent_outline_validation(self):
        tracker, rgb, base, hole, camera = self.scene()
        distorted = np.array([[1., .3, -27], [0, 1, 0], [0, 0, 1]])
        with patch('scripts.insert_key_grasp.insertion_base.fit_base_transform',
                   side_effect=lambda reference, current, entry: (distorted, np.ones(len(reference), bool), 0.)):
            record = tracker.update(rgb, base, hole, np.zeros_like(hole), camera)
        self.assertEqual(record['method'], 'calibrated_outline')
        self.assertIn('reference points disagree', record['texture_failure'])
        np.testing.assert_allclose(record['hole_xy'], [115, 90], atol=.1)

    def test_displaced_outline_cannot_validate_wrong_base(self):
        tracker, rgb, base, hole, camera = self.scene()
        tracker.outline_only = True
        with self.assertRaisesRegex(RuntimeError, 'outline does not match'):
            tracker.update(rgb, np.roll(base, 15, axis=1), hole, np.zeros_like(hole), camera)

    def test_occlusion_notches_are_not_treated_as_housing_edges(self):
        reference = np.zeros((180, 240), np.uint8)
        cv2.circle(reference, (120, 90), 65, 1, -1)
        observed = reference.copy()
        reference[78:102, 120:] = 0
        observed[90:, 108:132] = 0
        homography, witnesses, residual = fit_base_outline(
            reference, observed > 0, np.zeros_like(observed, bool), np.eye(3), [120, 90])
        np.testing.assert_allclose(transform_points([[120, 90]], homography), [[120, 90]], atol=.1)
        self.assertGreater(len(witnesses), 80)
        self.assertLess(residual, 1.5)
        self.assertGreater(np.linalg.norm(witnesses - [120, 90], axis=1).min(), 60)

    def test_clipped_reference_border_is_not_matched_after_motion(self):
        reference = np.zeros((180, 240), np.uint8)
        cv2.circle(reference, (120, 40), 65, 1, -1)   # housing clipped at the top
        observed = np.zeros_like(reference)
        cv2.circle(observed, (120, 55), 65, 1, -1)
        homography = np.array([[1., 0., 0.], [0., 1., 15.], [0., 0., 1.]])
        fitted, witnesses, residual = fit_base_outline(
            reference, observed > 0, np.zeros_like(observed, bool), homography, [120, 40])
        np.testing.assert_allclose(transform_points([[120, 40]], fitted), [[120, 55]], atol=.1)
        self.assertGreater(len(witnesses), 80)
        self.assertLess(residual, 1.5)

    def test_visible_base_can_support_long_slit_occlusion(self):
        tracker, rgb, base, hole, camera = self.scene()
        key = np.zeros_like(hole)
        key[75:105, 100:145] = True
        rgb[key] = 0
        for _ in range(25):
            record = tracker.update(rgb, base & ~key, hole & ~key, key, camera)
            self.assertTrue(record['usable'])
            self.assertTrue(record['hole_occluded'])

    def test_missing_visible_slit_is_tolerated_briefly(self):
        tracker, rgb, base, hole, camera = self.scene()
        # SAM2 can drop the small opening while the key sweeps over it; the base
        # homography still carries its position, so a short gap must not abort.
        record = tracker.update(rgb, base, np.zeros_like(hole), np.zeros_like(hole), camera)
        self.assertTrue(record['usable'])
        self.assertFalse(record['hole_visible'])
        self.assertEqual(record['invisible_frames'], 1)

    def test_missing_visible_slit_is_bounded(self):
        tracker, rgb, base, hole, camera = self.scene()
        for _ in range(HOLE_INVISIBLE_BUDGET):
            tracker.update(rgb, base, np.zeros_like(hole), np.zeros_like(hole), camera)
        with self.assertRaisesRegex(RuntimeError, 'stayed invisible'):
            tracker.update(rgb, base, np.zeros_like(hole), np.zeros_like(hole), camera)

    def test_base_carries_the_opening_shape_while_sam2_loses_it(self):
        tracker, rgb, base, hole, camera = self.scene()
        camera[0, 3] += .004
        homography = np.array([[1., 0, -6], [0, 1, 0], [0, 0, 1]])
        def warp(value):
            return cv2.warpPerspective(value.astype(np.uint8), homography, (240, 180))
        before = tracker.expected_hole.copy()
        tracker.update(warp(rgb), warp(base) > 0, np.zeros_like(hole), np.zeros_like(hole), camera)
        moved = tracker.expected_hole
        self.assertGreater(np.count_nonzero(moved), 0)
        before_xy = np.column_stack(np.nonzero(before))[:, ::-1].mean(0)
        moved_xy = np.column_stack(np.nonzero(moved))[:, ::-1].mean(0)
        np.testing.assert_allclose(moved_xy - before_xy, [-6., 0.], atol=.6)

    def test_degenerate_or_one_sided_features_are_rejected(self):
        reference = np.array([[column, row] for row in (10, 20, 30) for column in (10, 20, 30)], np.float32)
        with self.assertRaisesRegex(RuntimeError, 'surround'):
            fit_base_transform(reference, reference, [100, 100])
        with self.assertRaisesRegex(RuntimeError, 'Too few'):
            fit_base_transform(reference[:2], reference[:2], [15, 15])

    def test_ransac_rejects_bad_matches(self):
        reference = np.array([[column, row] for row in (20, 50, 80) for column in (20, 50, 80)], np.float32)
        current = reference + [3, -4]
        current[0] += [15, 20]
        homography, selected, _ = fit_base_transform(reference, current, [50, 50])
        self.assertFalse(selected[0])
        np.testing.assert_allclose(transform_points([[50, 50]], homography), [[53, 46]], atol=.01)

    def test_base_annotation_required_and_separated(self):
        annotation = {'action': 'keep', 'key_box': [10, 10, 40, 40], 'hole_box': [45, 45, 60, 54],
                      'key_tip': [25, 12], 'key_anchor': [24, 30], 'hole_entry': [48, 48],
                      'hole_axis': [[48, 48], [55, 48]], 'base_box': [20, 20, 64, 64],
                      'base_points': [[25, 25], [61, 61]]}
        self.assertEqual(validate_annotation(annotation, (64, 64), require_base=True)[0], 'keep')
        with self.assertRaisesRegex(RuntimeError, 'too close'):
            validate_annotation({**annotation, 'base_points': [[25, 25], [26, 26]]},
                                (64, 64), require_base=True)
        del annotation['base_box']
        with self.assertRaisesRegex(RuntimeError, 'Malformed'):
            validate_annotation(annotation, (64, 64), require_base=True)

    def test_annotator_uses_the_deepseek_harness_interface(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'wrist.png'
            path.write_bytes(b'fake image for payload inspection')
            request = {'image_size': [640, 480], 'instruction': 'test', 'wrist_image': str(path),
                       'guide_image': str(path), 'head_image': '/nonexistent/head.png'}
            with patch('scripts.insert_key_grasp.insertion_vlm_deepseek.urlopen') as mocked:
                mocked.return_value.__enter__.return_value.read.return_value = json.dumps({
                    'choices': [{'message': {'content': '```json\n{"action": "keep"}\n```'}}]}).encode()
                self.assertEqual(annotate(request, 'https://example.invalid/v1', api_key='test-key'),
                                 {'action': 'keep'})
                call = mocked.call_args.args[0]
            payload = json.loads(call.data)
            self.assertEqual(payload['model'], 'DeepSeek-V4.1-Flash')
            self.assertEqual(call.full_url, 'https://example.invalid/v1/chat/completions')
            self.assertEqual(call.get_header('Authorization'), 'Bearer test-key')
            content = payload['messages'][0]['content']
            self.assertEqual(sum(part['type'] == 'image_url' for part in content), 2)
            self.assertNotIn('head_image', json.dumps(payload))


if __name__ == '__main__':
    unittest.main()
