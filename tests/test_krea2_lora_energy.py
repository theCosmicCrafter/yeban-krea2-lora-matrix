import os
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from custom_nodes.Yeban_Krea2_Lora_Matrix import krea2_lora_energy as energy


def pair(block, a, b, suffix="lora"):
    base = f"diffusion_model.blocks.{block}.attn.wq"
    if suffix == "lora":
        return {
            f"{base}.lora_A.weight": a,
            f"{base}.lora_B.weight": b,
        }
    return {
        f"{base}.lora_down.weight": a,
        f"{base}.lora_up.weight": b,
    }


class Krea2EnergyTests(unittest.TestCase):
    def setUp(self):
        energy.clear_energy_cache()

    def test_gram_formula_matches_materialized_delta(self):
        generator = torch.Generator().manual_seed(7)
        a = torch.randn(3, 5, generator=generator)
        b = torch.randn(4, 3, generator=generator)
        expected = float(torch.linalg.matrix_norm(b @ a, ord="fro").square().item())
        self.assertAlmostEqual(energy.delta_energy_sq(a, b), expected, places=4)

    def test_six_area_shares_sum_to_one_hundred_and_peak_is_preserved(self):
        tensors = {}
        for block in range(28):
            scale = 5.0 if block in (8, 9, 10, 11) else 1.0
            tensors.update(pair(block, torch.eye(2), torch.eye(2) * scale))
        tensors.update(
            {
                "diffusion_model.txtfusion.layerwise_blocks.0.attn.wq.lora_A.weight": torch.eye(2),
                "diffusion_model.txtfusion.layerwise_blocks.0.attn.wq.lora_B.weight": torch.eye(2),
            }
        )

        result = energy.analyze_tensors(tensors)
        shares = [area["energy_percent"] for area in result["functional_areas"]]
        self.assertTrue(result["ok"])
        self.assertAlmostEqual(sum(shares), 100.0, places=7)
        self.assertEqual(max(range(6), key=shares.__getitem__), 2)
        self.assertEqual(result["dit"]["pair_count"], 28)
        self.assertEqual(result["txtfusion"]["pair_count"], 1)
        self.assertTrue(result["txtfusion"]["should_disable_for_block_analysis"])

    def test_zero_txtfusion_energy_does_not_request_disable(self):
        tensors = pair(0, torch.eye(2), torch.eye(2))
        tensors.update(
            {
                "diffusion_model.txtfusion.projector.lora_A.weight": torch.eye(2),
                "diffusion_model.txtfusion.projector.lora_B.weight": torch.zeros(2, 2),
            }
        )
        result = energy.analyze_tensors(tensors)
        self.assertEqual(result["txtfusion"]["pair_count"], 1)
        self.assertFalse(result["txtfusion"]["should_disable_for_block_analysis"])

    def test_down_up_keys_are_supported(self):
        result = energy.analyze_tensors(pair(27, torch.eye(2), torch.eye(2), suffix="down_up"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["dit"]["blocks"][27]["pair_count"], 1)
        self.assertAlmostEqual(result["functional_areas"][5]["energy_percent"], 100.0)

    def test_real_safetensors_is_cached_by_file_fingerprint(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "probe.safetensors")
            save_file(pair(10, torch.eye(2), torch.eye(2)), path, metadata={"format": "pt"})
            original = energy.folder_paths.get_full_path
            energy.folder_paths.get_full_path = lambda kind, name: path
            try:
                first = energy.energy_for_lora("probe.safetensors")
                second = energy.energy_for_lora("probe.safetensors")
            finally:
                energy.folder_paths.get_full_path = original

        self.assertTrue(first["ok"])
        self.assertFalse(first["cache_hit"])
        self.assertTrue(second["cache_hit"])
        self.assertEqual(first["fingerprint"], second["fingerprint"])
        self.assertAlmostEqual(first["functional_areas"][2]["energy_percent"], 100.0)


if __name__ == "__main__":
    unittest.main()
