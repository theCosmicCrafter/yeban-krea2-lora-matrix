import json
import unittest

from custom_nodes.Yeban_Krea2_Lora_Matrix.krea2_lora_layer_matrix_v2 import (
    MATRIX_MODE_WEIGHTED_MIX,
    NODE_CLASS_MAPPINGS,
    Krea2LoraFunctionalMatrixLoaderV2,
)


class Krea2LoraFunctionalMatrixV2Tests(unittest.TestCase):
    def setUp(self):
        self.loader = Krea2LoraFunctionalMatrixLoaderV2()

    @staticmethod
    def _value(mode=MATRIX_MODE_WEIGHTED_MIX, *, second_on=True):
        return {
            "matrix_mode": mode,
            "groups": [
                {
                    "id": "photography",
                    "title": "摄影",
                    "loras": [
                        {
                            "id": "a",
                            "visual_index": 0,
                            "on": True,
                            "lora": "a.safetensors",
                            "strength": 1.0,
                            "functional_weights": [0.2, 0.9, 0.0, 0.5, 0.0, 0.0],
                        },
                        {
                            "id": "b",
                            "visual_index": 1,
                            "on": second_on,
                            "lora": "b.safetensors",
                            "strength": 0.5,
                            "functional_weights": [0.8, 0.1, 0.0, 0.5, 0.0, 0.0],
                        },
                    ],
                }
            ],
        }

    def test_new_node_is_registered_without_replacing_v1(self):
        self.assertIn("Krea2LoraFunctionalMatrixLoaderV1", NODE_CLASS_MAPPINGS)
        self.assertIs(
            NODE_CLASS_MAPPINGS["Krea2LoraFunctionalMatrixLoaderV2"],
            Krea2LoraFunctionalMatrixLoaderV2,
        )

    def test_missing_mode_defaults_to_weighted_mix_for_compatibility(self):
        value = self._value()
        value.pop("matrix_mode")
        self.assertEqual(
            self.loader._functional_matrix_mode(value), MATRIX_MODE_WEIGHTED_MIX
        )

    def test_legacy_single_owner_flag_does_not_rewrite_matrix(self):
        value = self._value("single_owner")
        groups = self.loader._functional_groups_for_mode(
            value, "single_owner"
        )
        a, b = groups[0]["loras"]
        self.assertEqual(a["functional_weights"], [0.2, 0.9, 0.0, 0.5, 0.0, 0.0])
        self.assertEqual(b["functional_weights"], [0.8, 0.1, 0.0, 0.5, 0.0, 0.0])

    def test_weighted_mix_preserves_arbitrary_values(self):
        groups = self.loader._functional_groups_for_mode(
            self._value(MATRIX_MODE_WEIGHTED_MIX), MATRIX_MODE_WEIGHTED_MIX
        )
        self.assertEqual(
            groups[0]["loras"][0]["functional_weights"],
            [0.2, 0.9, 0.0, 0.5, 0.0, 0.0],
        )
        self.assertEqual(
            groups[0]["loras"][1]["functional_weights"],
            [0.8, 0.1, 0.0, 0.5, 0.0, 0.0],
        )

    def test_snapshot_records_effective_weights_and_group_state(self):
        groups = self.loader._functional_groups_for_mode(
            self._value(), MATRIX_MODE_WEIGHTED_MIX
        )
        for group in groups:
            for item in group["loras"]:
                item["normalized_strength"] = item["strength"]
        snapshot = self.loader._functional_execution_snapshot(
            MATRIX_MODE_WEIGHTED_MIX, groups
        )
        first_row = snapshot["effective_matrix"][0]["rows"][0]
        self.assertAlmostEqual(first_row["effective_total"], 0.6)
        self.assertEqual([item["lora_id"] for item in first_row["assignments"]], ["a", "b"])
        self.assertEqual(first_row["assignments"][0]["assignment_weight"], 0.2)
        self.assertEqual(first_row["assignments"][1]["assignment_weight"], 0.8)
        self.assertEqual(snapshot["group_states"][0]["state"], "enabled")

    def test_snapshot_marks_group_disabled_when_no_lora_is_active(self):
        value = self._value()
        for item in value["groups"][0]["loras"]:
            item["on"] = False
        groups = self.loader._functional_groups_for_mode(
            value, MATRIX_MODE_WEIGHTED_MIX
        )
        snapshot = self.loader._functional_execution_snapshot(
            MATRIX_MODE_WEIGHTED_MIX, groups
        )
        self.assertFalse(snapshot["group_states"][0]["enabled"])
        self.assertEqual(snapshot["group_states"][0]["active_lora_count"], 0)

    def test_config_hash_is_stable_and_changes_with_matrix(self):
        first = self.loader._functional_groups_for_mode(
            self._value(MATRIX_MODE_WEIGHTED_MIX), MATRIX_MODE_WEIGHTED_MIX
        )
        second = self.loader._functional_groups_for_mode(
            self._value(MATRIX_MODE_WEIGHTED_MIX), MATRIX_MODE_WEIGHTED_MIX
        )
        before = self.loader._functional_config_hash(MATRIX_MODE_WEIGHTED_MIX, first)
        self.assertEqual(
            before,
            self.loader._functional_config_hash(MATRIX_MODE_WEIGHTED_MIX, second),
        )
        second[0]["loras"][0]["functional_weights"][0] = 0.3
        self.assertNotEqual(
            before,
            self.loader._functional_config_hash(MATRIX_MODE_WEIGHTED_MIX, second),
        )

    def test_load_result_contains_execution_ui_and_compatible_stack(self):
        def fake_apply(model, groups, _strength_field):
            applied = {group["id"]: list(group["loras"]) for group in groups}
            hits = {group["id"]: [0] * 12 for group in groups}
            diagnostics = {
                "raw_keys": 0,
                "parsed_patches": 0,
                "accepted_patches": 0,
                "shared_patches": 0,
            }
            return "patched", applied, hits, diagnostics

        self.loader._apply_matrix_loras = fake_apply
        output = self.loader.load_loras("base", dynamic_groups=self._value())
        model, note, stack = output["result"]
        ui_snapshot = json.loads(output["ui"]["krea2_matrix_execution"][0])

        self.assertEqual(model, "patched")
        self.assertEqual(stack["kind"], "krea2_layer_matrix_v2")
        self.assertEqual(stack["functional_schema_version"], 2)
        self.assertEqual(stack["matrix_mode"], MATRIX_MODE_WEIGHTED_MIX)
        self.assertEqual(stack["config_hash"], ui_snapshot["config_hash"])
        self.assertIn("有效权重 = 矩阵分配值 × 顶部 LoRA 倍率", note)
        self.assertIn("实测归纳", note)


if __name__ == "__main__":
    unittest.main()
