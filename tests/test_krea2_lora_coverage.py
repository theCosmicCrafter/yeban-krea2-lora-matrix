import json
import os
import struct
import tempfile
import unittest

from custom_nodes.Yeban_Krea2_Lora_Matrix import krea2_lora_coverage as cov

P = ("attn.wq.lora_A.weight", "attn.wq.lora_B.weight")
TXTFUSION = [
    f"diffusion_model.txtfusion.{family}_blocks.{i}.attn.wq.{ab}.weight"
    for family in ("layerwise", "refiner")
    for i in range(2)
    for ab in ("lora_A", "lora_B")
] + ["diffusion_model.txtfusion.projector.lora_A.weight"]


def keys_for(blocks):
    return [f"diffusion_model.blocks.{b}.{p}" for b in blocks for p in P] + list(TXTFUSION)


def write_safetensors(path, keys):
    header = {
        key: {"dtype": "F16", "shape": [2, 2], "data_offsets": [i * 8, (i + 1) * 8]}
        for i, key in enumerate(keys)
    }
    header["__metadata__"] = {"format": "pt"}
    blob = json.dumps(header).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(blob)))
        handle.write(blob)
        handle.write(b"\0" * (8 * len(keys)))


class Krea2CoverageTests(unittest.TestCase):
    def test_amateur_slider_shape_marks_segments_2_to_8_dead(self):
        # Real file trains blocks 0-1 and 16-27 only (verified 2026-07-27).
        result = cov.coverage_for_keys(keys_for([0, 1] + list(range(16, 28))))
        self.assertEqual(
            result["alive"],
            [True] + [False] * 7 + [True] * 4,
        )
        self.assertEqual(result["txtfusion_keys"], len(TXTFUSION))
        self.assertEqual(result["other_keys"], 0)

    def test_full_coverage_lora_has_no_dead_segment(self):
        result = cov.coverage_for_keys(keys_for(range(28)))
        self.assertEqual(result["alive"], [True] * 12)
        self.assertEqual(len(result["blocks"]), 28)

    def test_txtfusion_keys_never_count_as_segment_coverage(self):
        # txtfusion.* is driven by the per-LoRA fusion mode, not the 12 cells.
        result = cov.coverage_for_keys(list(TXTFUSION))
        self.assertEqual(result["alive"], [False] * 12)
        self.assertEqual(result["blocks"], [])
        self.assertEqual(result["txtfusion_keys"], len(TXTFUSION))

    def test_out_of_range_blocks_are_reported_separately(self):
        result = cov.coverage_for_keys(keys_for([0, 30, 99]))
        self.assertEqual(result["in_range_blocks"], [0])
        self.assertEqual(result["out_of_range_blocks"], [30, 99])

    def test_reads_real_safetensors_header_and_caches_by_mtime(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "probe.safetensors")
            write_safetensors(path, keys_for([0, 1, 24, 25, 26, 27]))
            original = cov.folder_paths.get_full_path
            cov.folder_paths.get_full_path = lambda kind, name: path
            cov._cache.clear()
            try:
                first = cov.coverage_for_lora("probe.safetensors")
                second = cov.coverage_for_lora("probe.safetensors")
            finally:
                cov.folder_paths.get_full_path = original
        self.assertTrue(first["ok"])
        self.assertEqual(first["blocks"], [0, 1, 24, 25, 26, 27])
        self.assertEqual(first["alive"][0], True)
        self.assertEqual(first["alive"][1], False)
        self.assertEqual(first["alive"][11], True)
        self.assertIs(first, second)

    def test_truncated_file_reports_error_without_raising(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bad.safetensors")
            with open(path, "wb") as handle:
                handle.write(b"xx")
            original = cov.folder_paths.get_full_path
            cov.folder_paths.get_full_path = lambda kind, name: path
            cov._cache.clear()
            try:
                result = cov.coverage_for_lora("bad.safetensors")
            finally:
                cov.folder_paths.get_full_path = original
        self.assertFalse(result["ok"])
        self.assertIn("读取失败", result["error"])

    def test_missing_and_empty_names_fail_soft(self):
        original = cov.folder_paths.get_full_path
        cov.folder_paths.get_full_path = lambda kind, name: None
        cov._cache.clear()
        try:
            self.assertFalse(cov.coverage_for_lora("nope.safetensors")["ok"])
            self.assertFalse(cov.coverage_for_lora("")["ok"])
        finally:
            cov.folder_paths.get_full_path = original


class TxtfusionParityTests(unittest.TestCase):
    """Backend multiplier must match txtfusionMultiplier() in the JS."""

    def test_average_mode_equals_mean_of_twelve_cells(self):
        from custom_nodes.Yeban_Krea2_Lora_Matrix.krea2_lora_layer_matrix_v2 import Krea2LayerMatrixMixin

        for weights in ([0.0] * 11 + [3.0], [1.0] * 12, [0, 0, .5, 0, 1, 0, 0, 2, 0, 0, .5, 1]):
            expected = sum(weights) / 12
            actual = Krea2LayerMatrixMixin._txtfusion_multiplier(
                {"layer_weights": weights, "txtfusion_mode": "average"}
            )
            self.assertAlmostEqual(actual, expected, places=9)


if __name__ == "__main__":
    unittest.main()
