import unittest

from custom_nodes.Yeban_Krea2_Lora_Matrix.krea2_lora_layer_matrix_v2 import (
    Krea2LayerMatrixMixin,
    Krea2LoraLayerMatrixPostAdjusterV2,
)


class Krea2LayerMatrixTxtfusionTests(unittest.TestCase):
    def test_txtfusion_modes_resolve_expected_multipliers(self):
        weights = [0.0] * 7 + [2.0] + [0.0] * 4

        self.assertAlmostEqual(
            Krea2LayerMatrixMixin._txtfusion_multiplier(
                {"layer_weights": weights, "txtfusion_mode": "average"}
            ),
            2.0 / 12.0,
        )
        self.assertEqual(
            Krea2LayerMatrixMixin._txtfusion_multiplier(
                {"layer_weights": weights, "txtfusion_mode": "off"}
            ),
            0.0,
        )
        self.assertEqual(
            Krea2LayerMatrixMixin._txtfusion_multiplier(
                {"layer_weights": weights, "txtfusion_mode": "full"}
            ),
            1.0,
        )

    def test_old_workflow_defaults_to_average(self):
        groups = Krea2LayerMatrixMixin._matrix_groups_from_value(
            {
                "groups": [
                    {
                        "id": "camera",
                        "title": "相机",
                        "loras": [
                            {
                                "id": "canon",
                                "lora": "canon.safetensors",
                                "strength": 1.0,
                                "layer_weights": [1.0] * 12,
                            }
                        ],
                    }
                ]
            }
        )

        self.assertEqual(groups[0]["loras"][0]["txtfusion_mode"], "average")

    def test_invalid_mode_falls_back_to_average(self):
        self.assertEqual(Krea2LayerMatrixMixin._txtfusion_mode("unknown"), "average")

    def test_post_group_scale_multiplies_upstream_group_strengths(self):
        adjuster = Krea2LoraLayerMatrixPostAdjusterV2()
        base_model = object()
        stack = {
            "kind": "krea2_layer_matrix_v2",
            "base_model": base_model,
            "groups": [
                {
                    "id": "photography",
                    "title": "附加模型",
                    "loras": [
                        {"id": "a", "lora": "a.safetensors", "strength": 1.5, "normalized_strength": 1.5, "layer_weights": [1.0] * 12},
                        {"id": "b", "lora": "b.safetensors", "strength": 1.0, "normalized_strength": 1.0, "layer_weights": [1.0] * 12},
                        {"id": "c", "lora": "c.safetensors", "strength": 1.0, "normalized_strength": 1.0, "layer_weights": [1.0] * 12},
                    ],
                }
            ],
        }
        adjuster._apply_matrix_loras = lambda model, groups, field: (
            model,
            {group["id"]: list(group["loras"]) for group in groups},
            {},
            {},
        )

        _, _, scaled_stack = adjuster.adjust_loras(
            base_model,
            stack,
            dynamic_post_photography={"enabled": True, "scale": 0.5},
        )
        strengths = [item["post_strength"] for item in scaled_stack["groups"][0]["loras"]]

        self.assertEqual(strengths, [0.75, 0.5, 0.5])
        self.assertAlmostEqual(sum(strengths), 1.75)


if __name__ == "__main__":
    unittest.main()
