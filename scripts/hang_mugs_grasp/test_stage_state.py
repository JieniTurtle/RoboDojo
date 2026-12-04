"""Validation guard-rails for the hang_mugs stage-1 state file."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.hang_mugs_grasp.stage_state import LAYOUT, STAGE, VERSION, restore_state


class StageStateTest(unittest.TestCase):
    def _write(self, payload):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(payload, handle)
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return Path(handle.name)

    def test_rejects_unknown_layout_or_version(self):
        for payload in ({"version": 99, "layout": LAYOUT, "stage": STAGE},
                        {"version": VERSION, "layout": "other/arx_x5/0", "stage": STAGE},
                        {"version": VERSION, "layout": LAYOUT, "stage": "inserted"}):
            with self.assertRaises(ValueError):
                restore_state(self._write(payload), env=None, tip_pose=None)

    def test_rejects_invalid_holding_arm(self):
        payload = {"version": VERSION, "layout": LAYOUT, "stage": STAGE, "holding_arm": "both"}
        with self.assertRaises(ValueError):
            restore_state(self._write(payload), env=None, tip_pose=None)


if __name__ == "__main__":
    unittest.main()
