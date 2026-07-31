import unittest

from custom_nodes.Yeban_Krea2_Lora_Matrix.krea2_lora_layer_matrix_v2 import (
    KREA2_FUNCTIONAL_AREAS,
    Krea2LoraFunctionalMatrixLoaderV1,
    Krea2LoraLayerMatrixLoaderV2,
)


class Krea2LoraFunctionalMatrixTests(unittest.TestCase):
    def setUp(self):
        self.loader = Krea2LoraFunctionalMatrixLoaderV1()

    @staticmethod
    def _value(functional_weights=None, layer_weights=None):
        item = {
            "id": "demo",
            "lora": "demo.safetensors",
            "strength": 0.8,
            "txtfusion_mode": "average",
        }
        if functional_weights is not None:
            item["functional_weights"] = functional_weights
        if layer_weights is not None:
            item["layer_weights"] = layer_weights
        return {
            "functional_schema_version": 1,
            "groups": [
                {
                    "id": "photography",
                    "title": "摄影分组",
                    "loras": [item],
                }
            ],
        }

    def test_functional_areas_partition_all_twelve_segments(self):
        self.assertEqual(len(KREA2_FUNCTIONAL_AREAS), 6)
        covered = [
            segment
            for _, segment_indexes in KREA2_FUNCTIONAL_AREAS
            for segment in segment_indexes
        ]
        self.assertEqual(covered, list(range(12)))

    def test_expand_all_one_matches_legacy_all_one(self):
        self.assertEqual(
            self.loader._expand_functional_weights([1.0] * 6),
            [1.0] * 12,
        )

    def test_each_functional_value_expands_to_its_two_segments(self):
        functional = [0.0, 0.25, 0.5, 0.75, 1.25, 2.0]
        self.assertEqual(
            self.loader._expand_functional_weights(functional),
            [0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.25, 1.25, 2.0, 2.0],
        )

    def test_functional_weights_are_the_only_source_of_truth(self):
        groups = self.loader._functional_groups_from_value(
            self._value(
                functional_weights=[0, 1, 2, 3, 4, 5],
                layer_weights=[9.0] * 12,
            )
        )
        item = groups[0]["loras"][0]
        self.assertEqual(item["functional_weights"], [0, 1, 2, 3, 4, 5])
        self.assertEqual(item["layer_weights"], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])

    def test_missing_ids_do_not_drop_functional_weights(self):
        value = self._value(functional_weights=[0, 1, 2, 3, 4, 5])
        value["groups"][0].pop("id")
        value["groups"][0]["loras"][0].pop("id")

        item = self.loader._functional_groups_from_value(value)[0]["loras"][0]

        self.assertEqual(item["id"], "lora_1")
        self.assertEqual(item["functional_weights"], [0, 1, 2, 3, 4, 5])

    def test_legacy_layer_weights_are_not_silently_collapsed(self):
        groups = self.loader._functional_groups_from_value(
            self._value(layer_weights=list(range(12)))
        )
        item = groups[0]["loras"][0]
        self.assertEqual(item["functional_weights"], [1.0] * 6)
        self.assertEqual(item["layer_weights"], [1.0] * 12)

    def test_legacy_loader_still_preserves_twelve_values(self):
        legacy = Krea2LoraLayerMatrixLoaderV2._matrix_groups_from_value(
            self._value(layer_weights=list(range(12)))
        )
        self.assertEqual(legacy[0]["loras"][0]["layer_weights"], list(range(11)) + [10.0])

    def test_txtfusion_average_uses_expanded_twelve_values(self):
        groups = self.loader._functional_groups_from_value(
            self._value(functional_weights=[0, 0, 0, 1, 1, 1])
        )
        self.assertAlmostEqual(self.loader._txtfusion_multiplier(groups[0]["loras"][0]), 0.5)

    def test_single_functional_area_only_applies_its_physical_blocks(self):
        class FakeModel:
            def __init__(self, calls=None):
                self.model = object()
                self.calls = calls if calls is not None else []

            def clone(self):
                return FakeModel(self.calls)

            def add_patches(self, patches, strength):
                self.calls.append((set(patches), strength))
                return list(patches)

            def set_attachments(self, *_args):
                pass

        groups = self.loader._functional_groups_from_value(
            self._value(functional_weights=[0, 0, 1, 0, 0, 0])
        )
        self.loader._load_lora = lambda _name: ({}, None)
        self.loader._model_key_map = lambda _model: {}
        self.loader._convert_lora = lambda value: value
        self.loader._load_converted_lora = lambda _value, _key_map: {}
        self.loader._split_loaded_patches = lambda _loaded: (
            {block: {f"block_{block}": object()} for block in range(28)},
            {},
        )

        patched, _, _, _ = self.loader._apply_matrix_loras(
            FakeModel(), groups, "strength"
        )

        applied_keys = set().union(*(keys for keys, _ in patched.calls))
        self.assertEqual(applied_keys, {f"block_{block}" for block in range(8, 12)})
        self.assertEqual([strength for _, strength in patched.calls], [0.8, 0.8])

    def test_stack_stays_compatible_with_v2_consumers(self):
        captured = {}

        def fake_apply(model, groups, strength_field):
            captured["groups"] = groups
            captured["strength_field"] = strength_field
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
        model, _, stack = self.loader.load_loras(
            "base",
            dynamic_groups=self._value(functional_weights=[0, 1, 2, 3, 4, 5]),
        )
        self.assertEqual(model, "patched")
        self.assertEqual(stack["kind"], "krea2_layer_matrix_v2")
        self.assertEqual(stack["functional_schema_version"], 1)
        self.assertEqual(stack["groups"][0]["loras"][0]["layer_weights"], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
        self.assertEqual(captured["strength_field"], "normalized_strength")


if __name__ == "__main__":
    unittest.main()
