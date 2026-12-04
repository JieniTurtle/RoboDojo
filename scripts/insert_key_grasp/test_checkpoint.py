import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from scripts.insert_key_grasp.checkpoint import restore_checkpoint, save_checkpoint


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'checkpoint.json'
        left, right = object(), object()
        self.arm = Mock(joint_names=['joint1', 'gripper'], data=SimpleNamespace(
            joint_pos=torch.tensor([[.1, .2]]), joint_vel=torch.zeros(1, 2),
            joint_pos_target=torch.tensor([[.1, .05]]), joint_vel_target=torch.zeros(1, 2),
            joint_effort_target=torch.zeros(1, 2)))
        manager = SimpleNamespace(robot_list=[left, right], robot_key=[self.arm, self.arm],
                                  get_robot_by_arm_name={'left_arm': left, 'right_arm': right}.__getitem__)
        self.position = np.array([0., 0., 1.])
        quaternion = np.array([1., 0., 0., 0.])
        self.key = Mock()
        self.key.get_local_pose.return_value = (self.position, quaternion)
        self.key.get_linear_velocity.return_value = np.zeros(3)
        self.key.get_angular_velocity.return_value = np.zeros(3)
        slot = Mock()
        slot.get_state.return_value = {'root_pose': np.r_[np.zeros(3), quaternion]}
        layout = SimpleNamespace(get_instance_name=lambda _, label: label,
                                 get_scene_object=lambda _, name: {'key': self.key, 'slot': slot}[name],
                                 get_instance_pose=lambda *args, **kwargs: (self.position, quaternion))
        self.env = SimpleNamespace(device='cpu', scene_manager=SimpleNamespace(layout_manager=layout),
                                   robot_manager=manager, sim_step=Mock())
        self.left = left
        self.right = right
        self.tip_pose = lambda _: (np.array([0., 0., 1.03]), np.eye(3))
        save_checkpoint(self.path, self.env, self.tip_pose, 'pre_descent', {'image_size': [640, 480]},
                        {'action': 'keep'})

    def test_round_trip_preserves_gripper_drive_target(self):
        state = restore_checkpoint(self.path, self.env, self.tip_pose)
        self.assertEqual(state['stage'], 'pre_descent')
        torch.testing.assert_close(self.arm.write_joint_state_to_sim.call_args.args[0], torch.tensor([[.1, .2]]))
        torch.testing.assert_close(self.arm.set_joint_position_target.call_args.args[0], torch.tensor([[.1, .05]]))
        torch.testing.assert_close(self.key.set_local_pose.call_args.kwargs['translation'], torch.tensor([0., 0., 1.]))
        self.assertEqual(self.env.sim_step.call_count, 25)

    def test_restore_rejects_a_slipping_key(self):
        self.position[2] -= .004
        with self.assertRaisesRegex(RuntimeError, 'grasp was not stable'):
            restore_checkpoint(self.path, self.env, self.tip_pose)
        self.assertEqual(self.env.sim_step.call_count, 1)

    def test_stage_boundaries_verify_the_current_holding_arm(self):
        reference = {'initial_key': [0., 0., .9], 'initial_relative': [0., 0., -.03]}
        for stage, arm_name, robot in (('left_lifted', 'left_arm', self.left),
                                       ('right_transferred', 'right_arm', self.right),
                                       ('rotation_review', 'right_arm', self.right)):
            with self.subTest(stage=stage):
                tip_pose = Mock(side_effect=self.tip_pose)
                save_checkpoint(self.path, self.env, tip_pose, stage,
                                lift_reference=reference if stage == 'left_lifted' else None,
                                rotation_decision=({'action': 'flip', 'yaw_deg': -103.}
                                                   if stage == 'rotation_review' else None))
                state = restore_checkpoint(self.path, self.env, tip_pose)
                self.assertEqual(state['holding_arm'], arm_name)
                self.assertEqual(state['lift_reference'], reference if stage == 'left_lifted' else None)
                self.assertTrue(all(call.args == (robot,) for call in tip_pose.call_args_list))

    def test_left_lift_requires_a_reference(self):
        save_checkpoint(self.path, self.env, self.tip_pose, 'left_lifted')
        with self.assertRaisesRegex(ValueError, 'valid lift reference'):
            restore_checkpoint(self.path, self.env, self.tip_pose)
        self.env.sim_step.assert_not_called()

    def test_rotation_review_requires_the_initial_decision(self):
        save_checkpoint(self.path, self.env, self.tip_pose, 'rotation_review')
        with self.assertRaisesRegex(ValueError, 'rotation decision'):
            restore_checkpoint(self.path, self.env, self.tip_pose)
        self.env.sim_step.assert_not_called()
