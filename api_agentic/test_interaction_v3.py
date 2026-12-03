"""Regression checks for patch repair, contact feedback and complete rollouts."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(os.environ.get("P2P_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "api_agentic"), str(ROOT / "agentic"), str(ROOT)]
import interaction_v3 as s
import interaction_feedback_v3 as f
import runner


class Tests(unittest.TestCase):
    def test_patch_preserves_other_fields_and_reports_missing_collider_color(self):
        current = s.validate_scene(s.SCHEMA)
        result, error = s.apply_patches(json.dumps({"patches": [{"path": "/bodies/0/velocity", "value": [0, 1]}]}), current)
        self.assertFalse(error)
        self.assertEqual(result["bodies"][0]["velocity"], [0, 1])
        self.assertEqual(result["bodies"][0]["color"], current["bodies"][0]["color"])
        result, error = s.apply_patches(json.dumps({"patches": [{"path": "/obstacles", "value": [{"shape": "circle", "geometry": [0.5, 0.5, 0.1]}]}]}), current)
        self.assertIsNone(result)
        self.assertIn("obstacles[0]", error)
        self.assertIn("color", error)
        self.assertEqual(current["bodies"][0]["velocity"], [0, 0])

    def test_missing_simulated_body_penalized_and_full_prefix_scored(self):
        observed = np.zeros((32, 256, 256, 3), dtype=np.uint8)
        observed[:, 20:40, 20:40] = [0, 191, 255]
        observed[:, 20:40, 45:65] = [238, 238, 240]
        predicted = observed.copy()
        predicted[16:, 20:40, 45:65] = 0
        cmp = f.compare(observed, predicted, list(range(32)), ["#00bfff", "#eeeef0"])
        self.assertEqual(f.stages(cmp)[-1].positions[-1], 31)
        self.assertGreater(cmp.contact_loss(tuple(range(32))), 0)
        self.assertIn("#00bfff frame", f.stage_text(cmp, f.stages(cmp)[-1], [str(i) for i in range(32)]))

    def test_one_scene_four_stages_and_bounded_repair(self):
        args = SimpleNamespace(data=ROOT / "data/sft_v1", scene_count=1, seed=20261202,
            scenes=["scene_000052_base"], observed_frame_count=32, protected_baseline=True,
            sim_timeout=120, scaffold_rounds=0, stage_rounds=1, repair_rounds=1,
            max_tokens=4000, temperature=0.2, guard=0.02, min_improvement=0.005)
        with tempfile.TemporaryDirectory(prefix="p2p_test_") as tmp:
            scene = s.load_scenes(args, Path(tmp))[0]
            class FakeClient:
                calls = 0
                def complete(self, messages, **kwargs):
                    self.calls += 1
                    patch = {"path": "/obstacles", "value": [{"shape": "circle", "geometry": [0.5, 0.5, 0.1]}]} if self.calls == 1 else {"path": "/gravity", "value": [0, -9.8]}
                    return json.dumps({"patches": [patch]}), f"fake-{self.calls}", {}
            client = FakeClient()
            s.run_scene(scene, client, args)
            self.assertEqual(client.calls, 5)
            self.assertEqual([row["stage"] for row in scene.trace], ["framework", "scene", "scene", "motion", "contact", "dynamics"])
            self.assertIn("color", scene.trace[1]["error"])
            self.assertTrue(scene.trace[2]["runnable"])
            self.assertEqual(len(scene.stages[-1].positions), 32)
            self.assertEqual(len(scene.incumbent.rollout.frames), 204)

    def test_two_materials_change_motion_in_controlled_collision(self):
        top = {"shape": "box", "geometry": [.35, .58, .65, .73], "material": "elastic",
               "color": "#ff0000", "velocity": [0, 0], "stiffness": 1000, "density": 1}
        bottom = {"shape": "box", "geometry": [.2, .1, .8, .3], "material": "water",
                  "color": "#00bfff", "velocity": [0, 0], "stiffness": 1000, "density": 1}
        cfg = {"gravity": [0, -9.8], "background": "#000000", "bodies": [top], "obstacles": []}
        solo = runner.run(s.materialize(s.validate_scene(cfg), .002), 180, 120)
        cfg["bodies"].append(bottom)
        pair = runner.run(s.materialize(s.validate_scene(cfg), .002), 180, 120)
        self.assertFalse(solo.error or pair.error)
        def top_center(frame):
            mask = (frame[:, :, 0] > 200) & (frame[:, :, 1] < 80)
            return np.nonzero(mask)[0].mean()
        self.assertGreater(abs(top_center(pair.frames[-1]) - top_center(solo.frames[-1])), 2)


if __name__ == "__main__":
    unittest.main()
