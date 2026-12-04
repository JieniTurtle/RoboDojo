"""Pure-function tests for the VLM bounding-box plumbing (no network, no Isaac)."""
import unittest

from scripts.hang_mugs_grasp.vlm_bbox import REQUIRED, sam2_prompts, validate_boxes


def head_answer(**overrides):
    answer = {"view": "head", "image_size": [640, 480],
              "mug": [100, 180, 150, 240], "mug_handle": [145, 195, 168, 220],
              "branch": [340, 100, 450, 126]}
    answer.update(overrides)
    return answer


class BoxValidationTest(unittest.TestCase):
    def test_accepts_and_sorts_valid_boxes(self):
        boxes = validate_boxes(head_answer(mug_handle=[168, 220, 145, 195]))
        self.assertEqual(boxes["mug_handle"], [145.0, 195.0, 168.0, 220.0])
        self.assertEqual(set(boxes), set(REQUIRED["head"]))

    def test_clips_boxes_to_the_image(self):
        boxes = validate_boxes(head_answer(branch=[-20, -5, 900, 700]))
        self.assertEqual(boxes["branch"], [0.0, 0.0, 639.0, 479.0])

    def test_rejects_missing_and_tiny_boxes(self):
        with self.assertRaises(ValueError):
            validate_boxes(head_answer(branch=None))
        with self.assertRaises(ValueError):
            validate_boxes(head_answer(mug_handle=[10, 10, 12, 12]))
        with self.assertRaises(ValueError):
            validate_boxes(head_answer(mug=[1, 2, 3]))

    def test_wrist_view_does_not_require_branch(self):
        boxes = validate_boxes({"view": "left_wrist", "image_size": [640, 480],
                                "mug": [200, 150, 420, 400], "mug_handle": [380, 260, 430, 330]})
        self.assertEqual(set(boxes), {"mug", "mug_handle"})

    def test_sam2_prompts_seed_each_box_with_its_centre(self):
        prompts = sam2_prompts({"mug": [10, 20, 30, 40], "mug_handle": [12, 22, 28, 38],
                                "branch": [50, 60, 90, 80]}, [640, 480], REQUIRED["head"])
        self.assertEqual(prompts["image_size"], [640, 480])
        self.assertEqual([obj["name"] for obj in prompts["objects"]], list(REQUIRED["head"]))
        self.assertEqual([obj["id"] for obj in prompts["objects"]], [1, 2, 3])
        self.assertEqual(prompts["objects"][0]["points"], [[20.0, 30.0]])
        self.assertEqual(prompts["objects"][1]["labels"], [1])


if __name__ == "__main__":
    unittest.main()
