"""Offline checks for servo geometry and loss-of-observation guards."""
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.insert_key_grasp.transfer import (BowAnchor, KeyPoint, leftmost_mask_pixel, project,
    projected_grasp_center, projection_jacobian, select_roll_angles, triangulate,
    require_mask_support, wrist_centered_translation)


class TransferGeometryTests(unittest.TestCase):
    def test_bow_anchor_reprojects_after_wrist_roll_without_following_mask_centroid(self):
        intrinsics = np.array([[300., 0., 320.], [0., 300., 240.], [0., 0., 1.]])
        bow = np.array([.04, .02, -.6])
        donor_tip = np.array([0., 0., -.6])
        head_pose = np.eye(4)
        wrist_pose = np.eye(4)
        wrist_pose[0, 3] = .2
        observations = {name: {'grasp': project(bow, intrinsics, camera_pose),
                               'camera_K': intrinsics, 'camera_to_world': camera_pose}
                        for name, camera_pose in [('head', head_pose), ('wrist', wrist_pose)]}
        anchor = BowAnchor(observations, donor_tip, np.eye(3))
        wrist_pose[:3, :3] = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        prediction = project(anchor.world(donor_tip, np.eye(3)), intrinsics, wrist_pose)
        np.testing.assert_allclose(prediction, project(bow, intrinsics, wrist_pose))
        column, row = np.rint(prediction).astype(int)
        key_mask = np.zeros((480, 640), bool)
        key_mask[row-4:row+5, column:column+80] = True
        require_mask_support(prediction, key_mask)
        key_mask[:, :column+15] = False
        with self.assertRaisesRegex(RuntimeError, 'outside the visible key region'):
            require_mask_support(prediction, key_mask)

    def test_no_centroid_fallback_when_local_features_disappear(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        mask = np.zeros((100, 100), bool)
        mask[25:65, 20:70] = True
        tracker = KeyPoint([30., 40.])
        tracker.update(frame, mask)
        with self.assertRaisesRegex(RuntimeError, 'Local bow features lost'):
            tracker.update(frame, np.roll(mask, 10, axis=1))

    def test_roll_reverses_before_run37_joint_limit(self):
        start = 2.435848317721468
        angles = select_roll_angles(start,-3.14,3.14)
        self.assertEqual(list(angles),list(range(-10,-91,-10)))
        self.assertGreater(start+np.deg2rad(50),3.14)
        self.assertTrue(all(-3.14 < start+np.deg2rad(angle) < 3.14 for angle in angles))
        positive = Rotation.from_euler('x',90,degrees=True).as_matrix()
        negative = Rotation.from_euler('x',angles[-1],degrees=True).as_matrix()
        np.testing.assert_allclose(positive[:,1],-negative[:,1],atol=1e-12)

    def test_roll_uses_positive_when_possible_and_rejects_insufficient_range(self):
        self.assertEqual(list(select_roll_angles(0.,-3.14,3.14)),list(range(10,91,10)))
        with self.assertRaisesRegex(RuntimeError,'Neither'):
            select_roll_angles(0.,-1.,1.)

    def test_projected_grasp_center_is_invariant_under_wrist_motion(self):
        intrinsics = np.array([[400.,0,320],[0,400.,240],[0,0,1.]])
        camera_to_link = np.eye(4)
        cap_centers = np.array([[-.05,-.01,-.1],[.05,-.01,-.1]])
        target = projected_grasp_center(cap_centers,intrinsics,camera_to_link)
        np.testing.assert_allclose(target,[320.,280.])
        for angle in (0,10,90):
            link_to_world = np.eye(4)
            link_to_world[:3,:3] = Rotation.from_euler('x',angle,degrees=True).as_matrix()
            link_to_world[:3,3] = [.1,.2,.3]
            world_midpoint = link_to_world[:3,:3]@cap_centers.mean(axis=0)+link_to_world[:3,3]
            np.testing.assert_allclose(project(world_midpoint,intrinsics,link_to_world@camera_to_link),target)
        cap_centers[1,0] += .01
        np.testing.assert_allclose(projected_grasp_center(cap_centers,intrinsics,camera_to_link),[340.,280.])

    def test_wrist_centering_holds_advance_then_rejects_lateral_drift(self):
        K = np.array([[400.,0,320],[0,400.,240],[0,0,1.]])
        T = np.eye(4)
        R = np.column_stack([[0.,0.,-1.],[1.,0.,0.],[0.,-1.,0.]])
        position,key = np.array([0.,0.,-.2]),np.array([.04,-.03,-.3])
        target = [320.,275.]
        for _ in range(60):
            view = {'camera_K':K,'camera_to_world':T,'image_center_xy':[320.,240.],'midpoint':target,
                    'grasp':project(key,K,T).tolist()}
            delta,step = wrist_centered_translation(position,R,key,view)
            self.assertLessEqual(np.linalg.norm(delta),.008+1e-9)
            if not step['centered']:
                self.assertAlmostEqual(delta@R[:,0],0.,places=10)
                self.assertFalse(step['approach_enabled'])
            if step['reached']:
                break
            position += delta
            T[:3,3] += delta
        self.assertTrue(step['reached'])
        self.assertEqual(step['wrist_target_xy'],target)
        self.assertLess(step['wrist_center_error_px'],8.)
        self.assertAlmostEqual(step['axial_key_gap_m'],.035,places=3)
        _,image_center_step = wrist_centered_translation(position,R,key,{**view,'grasp':[320.,240.]})
        self.assertFalse(image_center_step['reached'])
        self.assertAlmostEqual(image_center_step['wrist_center_error_px'],35.)
        # A disturbed wrist at the correct approach depth must re-center, not
        # declare arrival or continue toward the key using its previous command.
        position[0] += .012
        T[0,3] += .012
        view['grasp'] = project(key,K,T).tolist()
        delta,step = wrist_centered_translation(position,R,key,view)
        self.assertFalse(step['reached'])
        self.assertFalse(step['approach_enabled'])
        self.assertAlmostEqual(delta@R[:,0],0.,places=10)
        T[:3,3] += delta
        self.assertLess(np.linalg.norm(project(key,K,T)-target),step['wrist_center_error_px'])

    def test_two_views_recover_target_and_jacobian_sign(self):
        K = np.array([[400.,0,320],[0,400.,240],[0,0,1.]])
        point = np.array([.02,-.03,-.7])
        observations = {}
        for index,x in enumerate((-.2,.2)):
            T = np.eye(4)
            T[0,3] = x
            pixel = project(point,K,T)
            observations[index] = {'grasp':pixel,'camera_K':K,'camera_to_world':T}
            J = projection_jacobian(point,K,T)
            # In a fixed head camera the object pixels move with the tool;
            # in its wrist camera a fixed object's pixels move the other way.
            shift = np.array([.0001,-.0002,.0003])
            np.testing.assert_allclose(project(point+shift,K,T)-pixel,J@shift,atol=.001)
            moved = T.copy()
            moved[:3,3] += shift
            np.testing.assert_allclose(project(point,K,moved)-pixel,-J@shift,atol=.001)
        np.testing.assert_allclose(triangulate(observations),point,atol=1e-10)
        observations[1]['grasp'] += [0.,50.]
        with self.assertRaisesRegex(RuntimeError,'disagree'):
            triangulate(observations)

    def test_empty_finger_mask_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'empty'):
            leftmost_mask_pixel(np.zeros((50,50),bool))

    def test_leftmost_pixel_uses_the_whole_mask(self):
        mask = np.zeros((50,50),bool)
        mask[10:40,20:40] = True
        mask[40,5] = True
        np.testing.assert_array_equal(leftmost_mask_pixel(mask),[5,40])
        mask[[12,20],5] = True
        np.testing.assert_array_equal(leftmost_mask_pixel(mask),[5,20])

    def test_selected_point_follows_rgb_motion_and_rejects_mask_loss(self):
        rng = np.random.default_rng(0)
        rgb = np.zeros((100,100,3),np.uint8)
        rgb[30:60,25:55] = rng.integers(40,255,(30,30,3),dtype=np.uint8)
        mask = np.zeros((100,100),bool)
        mask[30:60,25:55] = True
        tracker = KeyPoint([38.,42.])
        tracker.update(rgb,mask)
        transform = np.float32([[1,0,4],[0,1,3]])
        shifted = cv2.warpAffine(rgb,transform,(100,100))
        shifted_mask = cv2.warpAffine(mask.astype('uint8'),transform,(100,100))>0
        point,_ = tracker.update(shifted,shifted_mask)
        np.testing.assert_allclose(point,[42.,45.],atol=.5)
        with self.assertRaisesRegex(RuntimeError,'mask lost'):
            tracker.update(shifted,np.zeros_like(mask))


if __name__ == '__main__':
    unittest.main()
