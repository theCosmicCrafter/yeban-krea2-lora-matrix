"""Exact structural-energy analysis for Krea2 LoRA safetensors files.

Coverage only answers whether a block has patches.  This module measures how
large those patches are by computing the exact Frobenius energy of ``B @ A``
without materializing the often enormous dense delta matrix::

    ||B A||_F^2 = trace((B^T B)(A A^T))

The result is structural evidence, not a visual-semantic label.  DiT blocks
and TextFusion are reported separately so the matrix UI can keep its six-area
attribution honest.
"""

from __future__ import annotations

import copy
import math
import os
import re
import threading

import folder_paths
import torch
from safetensors import safe_open

from .krea2_lora_dynamic_group_loader_v3 import KREA2_LAYER_RANGES


ANALYSIS_VERSION = 2
_BLOCK_RE = re.compile(r"(?:^|\.)diffusion_model\.blocks\.(\d+)(?:\.|$)")
_TXTFUSION_RE = re.compile(r"(?:^|\.)diffusion_model\.txtfusion\.")
_PAIR_PATTERNS = (
    (re.compile(r"^(.+)\.lora_A\.weight$"), "A"),
    (re.compile(r"^(.+)\.lora_B\.weight$"), "B"),
    (re.compile(r"^(.+)\.lora_down\.weight$"), "A"),
    (re.compile(r"^(.+)\.lora_up\.weight$"), "B"),
)
_FUNCTIONAL_AREAS = (
    ("Composition & Form", (0, 1)),
    ("Subject Features", (2, 3)),
    ("Style & Brushwork", (4, 5)),
    ("Color & Lighting", (6, 7)),
    ("Material & Texture", (8, 9)),
    ("Detail Quality", (10, 11)),
)

_cache: dict[str, tuple[tuple[int, int], dict]] = {}
_analysis_lock = threading.Lock()


def _pair_parts(key):
    text = str(key)
    for pattern, side in _PAIR_PATTERNS:
        match = pattern.match(text)
        if match:
            return match.group(1), side
    return None


def _linear_factors(a, b):
    """Return two-dimensional factors when the pair represents a linear delta."""
    if a.ndim > 2 and all(int(size) == 1 for size in a.shape[2:]):
        a = a.reshape(a.shape[0], -1)
    if b.ndim > 2 and all(int(size) == 1 for size in b.shape[2:]):
        b = b.reshape(b.shape[0], b.shape[1])
    if a.ndim != 2 or b.ndim != 2 or int(a.shape[0]) != int(b.shape[1]):
        return None
    return a.float(), b.float()


def delta_energy_sq(a, b):
    """Compute exact ``||B @ A||_F^2`` without expanding ``B @ A``."""
    factors = _linear_factors(a, b)
    if factors is None:
        raise ValueError("LoRA factors are not a compatible linear pair")
    a, b = factors
    gram_b = b.transpose(0, 1).matmul(b)
    gram_a = a.matmul(a.transpose(0, 1))
    value = float(torch.trace(gram_b.matmul(gram_a)).item())
    return max(0.0, value)


def _block_payload(block_energy, block_pairs):
    frobenius = [math.sqrt(max(0.0, block_energy.get(index, 0.0))) for index in range(28)]
    mean_frobenius = sum(frobenius) / len(frobenius) if frobenius else 0.0
    total_sq = sum(max(0.0, block_energy.get(index, 0.0)) for index in range(28))
    return [
        {
            "block": index,
            "pair_count": int(block_pairs.get(index, 0)),
            "energy_sq": block_energy.get(index, 0.0),
            "energy_percent": (block_energy.get(index, 0.0) / total_sq * 100.0) if total_sq else 0.0,
            "relative_to_mean_block": (frobenius[index] / mean_frobenius) if mean_frobenius else 0.0,
        }
        for index in range(28)
    ]


def _segment_payload(blocks, dit_energy_sq):
    result = []
    for index, (name, block_ids) in enumerate(KREA2_LAYER_RANGES):
        energy_sq = sum(blocks[block]["energy_sq"] for block in block_ids)
        relative = sum(blocks[block]["relative_to_mean_block"] for block in block_ids) / len(block_ids)
        result.append(
            {
                "index": index,
                "name": name,
                "blocks": list(block_ids),
                "energy_sq": energy_sq,
                "energy_percent": (energy_sq / dit_energy_sq * 100.0) if dit_energy_sq else 0.0,
                "mean_block_relative": relative,
            }
        )
    return result


def _functional_payload(segments, dit_energy_sq):
    result = []
    for index, (name, segment_ids) in enumerate(_FUNCTIONAL_AREAS):
        selected = [segments[segment] for segment in segment_ids]
        block_ids = [block for segment in selected for block in segment["blocks"]]
        energy_sq = sum(segment["energy_sq"] for segment in selected)
        block_relative = [
            segment["mean_block_relative"]
            for segment in selected
            for _ in segment["blocks"]
        ]
        result.append(
            {
                "index": index,
                "name": name,
                "segments": list(segment_ids),
                "blocks": block_ids,
                "energy_sq": energy_sq,
                "energy_percent": (energy_sq / dit_energy_sq * 100.0) if dit_energy_sq else 0.0,
                "mean_block_relative": (
                    sum(block_relative) / len(block_relative) if block_relative else 0.0
                ),
            }
        )
    return result


def analyze_tensors(tensors, metadata=None):
    """Analyze a mapping-like tensor source; primarily exposed for tests."""
    keys = list(tensors.keys())
    pairs = {}
    for key in keys:
        parsed = _pair_parts(key)
        if parsed:
            base, side = parsed
            pairs.setdefault(base, {})[side] = key

    block_energy = {}
    block_pairs = {}
    dit_energy_sq = 0.0
    txtfusion_energy_sq = 0.0
    dit_pairs = 0
    txtfusion_pairs = 0
    other_pairs = 0
    skipped_pairs = 0
    rank_counts = {}

    for base, sides in pairs.items():
        if set(sides) != {"A", "B"}:
            continue
        a = tensors[sides["A"]]
        b = tensors[sides["B"]]
        factors = _linear_factors(a, b)
        if factors is None:
            skipped_pairs += 1
            continue
        a, b = factors
        rank = int(a.shape[0])
        rank_counts[rank] = rank_counts.get(rank, 0) + 1
        energy_sq = delta_energy_sq(a, b)
        block_match = _BLOCK_RE.search(base)
        if block_match:
            block = int(block_match.group(1))
            if 0 <= block <= 27:
                block_energy[block] = block_energy.get(block, 0.0) + energy_sq
                block_pairs[block] = block_pairs.get(block, 0) + 1
                dit_energy_sq += energy_sq
                dit_pairs += 1
            else:
                other_pairs += 1
        elif _TXTFUSION_RE.search(base):
            txtfusion_energy_sq += energy_sq
            txtfusion_pairs += 1
        else:
            other_pairs += 1

    blocks = _block_payload(block_energy, block_pairs)
    segments = _segment_payload(blocks, dit_energy_sq)
    functional_areas = _functional_payload(segments, dit_energy_sq)
    total_energy_sq = dit_energy_sq + txtfusion_energy_sq
    return {
        "ok": bool(dit_pairs),
        "analysis_version": ANALYSIS_VERSION,
        "structural_semantics": "delta_energy_not_visual_semantics",
        "tensor_count": len(keys),
        "pair_count": dit_pairs + txtfusion_pairs + other_pairs,
        "skipped_pairs": skipped_pairs,
        "rank_counts": {str(rank): count for rank, count in sorted(rank_counts.items())},
        "dit": {
            "pair_count": dit_pairs,
            "energy_sq": dit_energy_sq,
            "energy_share_percent": (dit_energy_sq / total_energy_sq * 100.0) if total_energy_sq else 0.0,
            "blocks": blocks,
        },
        "segments": segments,
        "functional_areas": functional_areas,
        "txtfusion": {
            "pair_count": txtfusion_pairs,
            "energy_sq": txtfusion_energy_sq,
            "energy_share_percent": (
                txtfusion_energy_sq / total_energy_sq * 100.0 if total_energy_sq else 0.0
            ),
            "has_effective_delta": bool(txtfusion_pairs and txtfusion_energy_sq > 0.0),
        },
        "other_pairs": other_pairs,
        "metadata": dict(metadata or {}),
    }


class _SafeTensorMapping:
    def __init__(self, handle):
        self.handle = handle
        self._keys = list(handle.keys())

    def keys(self):
        return self._keys

    def __getitem__(self, key):
        return self.handle.get_tensor(key)


def energy_for_lora(lora_name):
    if not lora_name:
        return {"ok": False, "error": "no LoRA specified", "lora": lora_name}
    path = folder_paths.get_full_path("loras", lora_name)
    if not path or not os.path.isfile(path):
        return {"ok": False, "error": "LoRA file not found", "lora": lora_name}
    try:
        stat = os.stat(path)
        stamp = (int(stat.st_size), int(stat.st_mtime_ns))
    except OSError as error:
        return {"ok": False, "error": f"failed to stat file: {error}", "lora": lora_name}

    with _analysis_lock:
        cached = _cache.get(path)
        if cached and cached[0] == stamp:
            result = copy.deepcopy(cached[1])
            result["cache_hit"] = True
            return result
        try:
            with safe_open(path, framework="pt", device="cpu") as handle:
                result = analyze_tensors(_SafeTensorMapping(handle), handle.metadata())
        except Exception as error:  # noqa: BLE001 - surfaced to the UI as text
            result = {"ok": False, "error": f"energy analysis failed: {error}"}
        result.update(
            {
                "lora": lora_name,
                "fingerprint": {"size": stamp[0], "mtime_ns": stamp[1]},
                "cache_hit": False,
            }
        )
        _cache[path] = (stamp, copy.deepcopy(result))
        return result


def energy_for_loras(lora_names):
    result = {}
    for name in lora_names:
        if isinstance(name, str) and name and name not in result:
            result[name] = energy_for_lora(name)
    return result


def clear_energy_cache():
    count = len(_cache)
    _cache.clear()
    return count
