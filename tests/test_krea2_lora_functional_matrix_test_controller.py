import copy
import json
import unittest

from custom_nodes.Yeban_Krea2_Lora_Matrix.krea2_lora_layer_matrix_v2 import (
    Krea2LoraFunctionalMatrixTestControllerV1,
    NODE_CLASS_MAPPINGS,
)


class Krea2LoraFunctionalMatrixTestControllerTests(unittest.TestCase):
    def setUp(self):
        self.controller = Krea2LoraFunctionalMatrixTestControllerV1()
        self.base_model = object()
        self.captured = []

        def fake_apply(model, groups, field):
            self.captured.append(copy.deepcopy(groups))
            applied = {group["id"]: [] for group in groups}
            return f"case_{len(self.captured)}", applied, {}, {}

        self.controller._apply_matrix_loras = fake_apply

    def _stack(self):
        return {
            "kind": "krea2_layer_matrix_v2",
            "config_hash": "source123",
            "base_model": self.base_model,
            "groups": [
                {
                    "id": "main",
                    "title": "LoRA 作用矩阵",
                    "loras": [
                        {
                            "id": "a",
                            "lora": "Krea2\\A.safetensors",
                            "on": True,
                            "strength": 1.0,
                            "normalized_strength": 1.0,
                            "post_strength": 0.5,
                            "layer_weights": [1.0] * 12,
                            "functional_weights": [1.0] * 6,
                            "txtfusion_mode": "average",
                        },
                        {
                            "id": "b",
                            "lora": "Krea2\\B.safetensors",
                            "on": False,
                            "strength": 0.8,
                            "normalized_strength": 0.8,
                            "input_strength": 0.8,
                            "post_strength": 0.0,
                            "layer_weights": [0.5] * 12,
                            "txtfusion_mode": "full",
                        },
                    ],
                }
            ],
        }

    def _run(self, **kwargs):
        defaults = {
            "test_plan": "full",
            "include_disabled_loras": False,
            "isolation_weight": 1.0,
            "disable_txtfusion_for_area": True,
            "max_cases": 64,
            "area_weight_source": "controller_total_weights",
            "test_matrix_config": json.dumps(
                {"version": 1, "default_weights": [1.0] * 6, "loras": []}
            ),
        }
        defaults.update(kwargs)
        return self.controller.build_cases(
            self.base_model,
            self._stack(),
            **defaults,
        )

    def test_node_is_registered(self):
        self.assertIs(
            NODE_CLASS_MAPPINGS["Krea2LoraFunctionalMatrixTestControllerV1"],
            Krea2LoraFunctionalMatrixTestControllerV1,
        )

    def test_full_plan_outputs_baseline_current_lora_and_six_areas(self):
        models, labels, snapshots, count, columns, cells_per_grid = self._run()

        self.assertEqual(count, 9)
        self.assertEqual(len(models), count)
        self.assertEqual(len(labels), count)
        self.assertEqual(len(snapshots), count)
        self.assertEqual(columns, 6)
        self.assertEqual(cells_per_grid, 6)
        self.assertEqual(labels[0], "01 基线 | LoRA全关")
        self.assertEqual(labels[1], "02 全部LoRA | 当前矩阵")
        self.assertEqual(labels[2], "03 全部LoRA | 控制器六区")
        self.assertEqual(labels[3], "04 L1 构图形体 | 0-3 | 总 1.00")

    def test_current_case_uses_post_strength_without_double_patching(self):
        self._run(test_plan="quick")
        current_a, current_b = self.captured[1][0]["loras"]

        self.assertEqual(current_a["test_strength"], 0.5)
        self.assertEqual(current_b["test_strength"], 0.0)
        self.assertFalse(current_b["on"])

    def test_area_case_isolates_one_lora_one_area_and_disables_txtfusion(self):
        _, _, snapshots, _, _, _ = self._run(
            isolation_weight=1.25,
            area_weight_source="fixed_isolation_weight",
        )
        area_a, area_b = self.captured[3][0]["loras"]
        snapshot = json.loads(snapshots[3])

        self.assertTrue(area_a["on"])
        self.assertFalse(area_b["on"])
        self.assertEqual(area_a["test_strength"], 0.5)
        self.assertEqual(area_a["layer_weights"], [1.25, 1.25] + [0.0] * 10)
        self.assertEqual(area_a["functional_weights"], [1.25, 0, 0, 0, 0, 0])
        self.assertEqual(area_a["txtfusion_mode"], "off")
        self.assertEqual(snapshot["case_type"], "area")
        self.assertEqual(snapshot["details"]["blocks"], [0, 1, 2, 3])
        self.assertEqual(snapshot["details"]["effective_weight"], 0.625)
        self.assertEqual(
            snapshot["details"]["area_weight_source"],
            "fixed_isolation_weight",
        )
        self.assertEqual(snapshot["details"]["txtfusion_mode"], "off")
        self.assertEqual(snapshot["source_config_hash"], "source123")
        self.assertEqual(len(snapshot["case_hash"]), 8)

    def test_include_disabled_lora_uses_its_pre_disable_strength(self):
        _, labels, _, count, _, _ = self._run(
            test_plan="quick",
            include_disabled_loras=True,
        )
        disabled_case = self.captured[4][0]["loras"][1]

        self.assertEqual(count, 5)
        self.assertEqual(labels[4], "05 L2 B | 控制器六区")
        self.assertTrue(disabled_case["on"])
        self.assertEqual(disabled_case["test_strength"], 1.0)

    def test_areas_only_plan_returns_exactly_six_cases_per_active_lora(self):
        _, labels, _, count, columns, cells_per_grid = self._run(
            test_plan="areas_only"
        )

        self.assertEqual(count, 6)
        self.assertEqual(labels[0], "01 L1 构图形体 | 0-3 | 总 1.00")
        self.assertEqual(labels[-1], "06 L1 细节质感 | 21-27 | 总 1.00")
        self.assertEqual(columns, 6)
        self.assertEqual(cells_per_grid, 6)

    def test_max_cases_fails_before_any_model_is_patched(self):
        with self.assertRaisesRegex(ValueError, "creates 9 cases"):
            self._run(max_cases=8)
        self.assertEqual(self.captured, [])

    def test_current_matrix_area_uses_matrix_value_and_reports_total_weight(self):
        stack = self._stack()
        stack["groups"][0]["loras"][0]["functional_weights"] = [
            0.0,
            0.0,
            10.0,
            0.0,
            0.0,
            0.0,
        ]
        stack["groups"][0]["loras"][0]["layer_weights"] = [
            0.0,
            0.0,
            0.0,
            0.0,
            10.0,
            10.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
        stack["groups"][0]["loras"][0]["post_strength"] = 2.0

        models, labels, snapshots, _, _, _ = self.controller.build_cases(
            self.base_model,
            stack,
            test_plan="full",
            include_disabled_loras=False,
            isolation_weight=1.0,
            disable_txtfusion_for_area=True,
            max_cases=64,
            area_weight_source="current_matrix",
        )

        area_groups = self.captured[5]
        area_item = area_groups[0]["loras"][0]
        snapshot = json.loads(snapshots[5])
        self.assertEqual(models[5], "case_6")
        self.assertEqual(area_item["functional_weights"], [0, 0, 10.0, 0, 0, 0])
        self.assertEqual(area_item["test_strength"], 2.0)
        self.assertEqual(labels[5], "06 L1 画风笔触 | 8-11 | 总 20.00")
        self.assertEqual(snapshot["details"]["matrix_weight"], 10.0)
        self.assertEqual(snapshot["details"]["effective_weight"], 20.0)

    def test_full_plan_groups_every_enabled_lora_with_its_six_areas(self):
        stack = self._stack()
        second = stack["groups"][0]["loras"][1]
        second["on"] = True
        second["post_strength"] = 0.8

        _, labels, _, count, _, _ = self.controller.build_cases(
            self.base_model,
            stack,
            test_plan="full",
            include_disabled_loras=False,
            isolation_weight=1.0,
            disable_txtfusion_for_area=True,
            max_cases=64,
            area_weight_source="current_matrix",
        )

        self.assertEqual(count, 17)
        self.assertEqual(labels[2], "03 全部LoRA | 控制器六区")
        self.assertEqual(labels[3], "04 L1 A | 控制器六区")
        self.assertEqual(labels[9], "10 L1 细节质感 | 21-27 | 总 0.50")
        self.assertEqual(labels[10], "11 L2 B | 控制器六区")
        self.assertEqual(labels[16], "17 L2 细节质感 | 21-27 | 总 0.40")

    def test_controller_totals_ignore_loader_area_weights_and_top_strength(self):
        stack = self._stack()
        item = stack["groups"][0]["loras"][0]
        item["post_strength"] = 2.0
        item["functional_weights"] = [0.0] * 6
        item["layer_weights"] = [0.0] * 12
        config = {
            "version": 1,
            "default_weights": [1.0] * 6,
            "loras": [
                {
                    "group_id": "main",
                    "lora_id": "a",
                    "lora": "Krea2\\A.safetensors",
                    "total_weights": [3.0, 5.0, 20.0, 7.0, 9.0, 11.0],
                }
            ],
        }

        _, labels, snapshots, _, _, _ = self.controller.build_cases(
            self.base_model,
            stack,
            test_plan="full",
            include_disabled_loras=False,
            isolation_weight=1.0,
            disable_txtfusion_for_area=True,
            max_cases=64,
            area_weight_source="controller_total_weights",
            test_matrix_config=json.dumps(config),
        )

        controller_all = self.captured[2][0]["loras"][0]
        area_three = self.captured[5][0]["loras"][0]
        snapshot = json.loads(snapshots[5])
        self.assertEqual(controller_all["test_strength"], 1.0)
        self.assertEqual(controller_all["functional_weights"], config["loras"][0]["total_weights"])
        self.assertEqual(area_three["test_strength"], 1.0)
        self.assertEqual(area_three["functional_weights"], [0, 0, 20.0, 0, 0, 0])
        self.assertEqual(labels[5], "06 L1 画风笔触 | 8-11 | 总 20.00")
        self.assertEqual(snapshot["details"]["effective_weight"], 20.0)

    def test_uniform_total_overrides_all_saved_area_totals(self):
        stack = self._stack()
        item = stack["groups"][0]["loras"][0]
        item["functional_weights"] = [0.0] * 6
        item["layer_weights"] = [0.0] * 12
        config = {
            "version": 2,
            "default_weights": [1.0] * 6,
            "loras": [
                {
                    "group_id": "main",
                    "lora_id": "a",
                    "lora": "Krea2\\A.safetensors",
                    "uniform_enabled": True,
                    "uniform_total_weight": 20.0,
                    "total_weights": [3.0, 5.0, 7.0, 9.0, 11.0, 13.0],
                }
            ],
        }

        _, labels, _, _, _, _ = self.controller.build_cases(
            self.base_model,
            stack,
            test_plan="full",
            include_disabled_loras=False,
            isolation_weight=1.0,
            disable_txtfusion_for_area=True,
            max_cases=64,
            area_weight_source="controller_total_weights",
            test_matrix_config=json.dumps(config),
        )

        controller_all = self.captured[2][0]["loras"][0]
        self.assertEqual(controller_all["functional_weights"], [20.0] * 6)
        for case_index in range(3, 9):
            area_item = self.captured[case_index][0]["loras"][0]
            self.assertEqual(sum(area_item["functional_weights"]), 20.0)
            self.assertIn("总 20.00", labels[case_index])


if __name__ == "__main__":
    unittest.main()
