import json
import unittest

from custom_nodes.Yeban_Krea2_Lora_Matrix.krea2_lora_layer_matrix_v2 import (
    NODE_CLASS_MAPPINGS,
    Krea2LoraFunctionalMatrixPostAdjusterV3,
)


class Krea2LoraFunctionalPostV3Tests(unittest.TestCase):
    def setUp(self):
        self.adjuster = Krea2LoraFunctionalMatrixPostAdjusterV3()
        self.base_model = object()

    def _stack(self):
        return {
            "kind": "krea2_layer_matrix_v2",
            "base_model": self.base_model,
            "groups": [
                {
                    "id": "main",
                    "title": "主矩阵",
                    "loras": [
                        {
                            "id": "demo",
                            "lora": "demo.safetensors",
                            "strength": 2.0,
                            "normalized_strength": 2.0,
                            "layer_weights": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
                        }
                    ],
                }
            ],
        }

    def _run(self, settings):
        captured = {}

        def fake_apply(model, groups, field):
            captured["groups"] = groups
            captured["field"] = field
            applied = {group["id"]: list(group["loras"]) for group in groups}
            return model, applied, {}, {}

        self.adjuster._apply_matrix_loras = fake_apply
        output = self.adjuster.adjust_loras(
            self.base_model,
            self._stack(),
            dynamic_post_main=settings,
        )
        return output, captured

    def test_new_post_node_is_registered(self):
        self.assertIs(
            NODE_CLASS_MAPPINGS["Krea2LoraFunctionalMatrixPostAdjusterV3"],
            Krea2LoraFunctionalMatrixPostAdjusterV3,
        )

    def test_six_area_scales_multiply_physical_segment_pairs(self):
        output, captured = self._run(
            {
                "enabled": True,
                "scale": 0.5,
                "functional_scales": [0, 0.5, 1, 2, 1.5, 0.25],
            }
        )
        _, note, stack = output["result"]
        item = stack["groups"][0]["loras"][0]

        self.assertEqual(captured["field"], "post_strength")
        self.assertEqual(item["input_strength"], 2.0)
        self.assertEqual(item["post_strength"], 1.0)
        self.assertEqual(
            item["layer_weights"],
            [0, 0, 1, 1, 3, 3, 8, 8, 7.5, 7.5, 1.5, 1.5],
        )
        self.assertEqual(item["functional_post_scales"], [0, 0.5, 1, 2, 1.5, 0.25])
        self.assertIn("六区倍率", note)
        self.assertEqual(stack["functional_post_schema_version"], 1)

    def test_execution_snapshot_records_effective_totals(self):
        output, _ = self._run(
            {
                "enabled": True,
                "scale": 0.5,
                "functional_scales": [0, 0.5, 1, 2, 1.5, 0.25],
            }
        )
        stack = output["result"][2]
        ui = json.loads(output["ui"]["krea2_functional_post_execution"][0])
        rows = stack["execution_snapshot"]["effective_matrix"][0]["rows"]

        self.assertEqual(rows[0]["effective_total"], 0.0)
        self.assertEqual(rows[1]["effective_total"], 1.0)
        self.assertEqual(rows[3]["effective_total"], 8.0)
        self.assertEqual(ui["config_hash"], stack["config_hash"])

    def test_group_disable_sets_post_strength_and_snapshot_state_to_zero(self):
        output, _ = self._run(
            {
                "enabled": False,
                "scale": 3.0,
                "functional_scales": [2, 2, 2, 2, 2, 2],
            }
        )
        stack = output["result"][2]
        item = stack["groups"][0]["loras"][0]
        state = stack["execution_snapshot"]["group_states"][0]

        self.assertEqual(item["post_strength"], 0.0)
        self.assertFalse(state["enabled"])
        self.assertFalse(state["group_enabled"])

    def test_config_hash_changes_when_one_area_scale_changes(self):
        first, _ = self._run(
            {"enabled": True, "scale": 1, "functional_scales": [1, 1, 1, 1, 1, 1]}
        )
        second, _ = self._run(
            {"enabled": True, "scale": 1, "functional_scales": [1, 1, 1, 1, 1, 0.5]}
        )
        self.assertNotEqual(
            first["result"][2]["config_hash"],
            second["result"][2]["config_hash"],
        )


if __name__ == "__main__":
    unittest.main()
