"""Report which Krea2 DiT blocks a LoRA actually touches.

The matrix loader shows 12 segment cells per LoRA, but a given LoRA often only
trains part of the 28 DiT blocks.  Cells that map to untrained blocks look
identical to live ones, so users end up tuning knobs that cannot do anything.

This module answers "which of the 12 segments are alive for this file?" by
reading only the safetensors JSON header - no tensor data, no torch, no model.
Raw LoRA keys already carry the ``diffusion_model.blocks.<n>`` prefix, so the
header alone is enough.
"""

import json
import os
import re
import struct

import folder_paths

from .krea2_lora_dynamic_group_loader_v3 import KREA2_LAYER_RANGES

# Same strict pattern the loader uses to bucket patches into segments.
_BLOCK_RE = re.compile(r"(?:^|\.)diffusion_model\.blocks\.(\d+)(?:\.|$)")
# txtfusion.* holds layerwise_blocks / refiner_blocks / projector.  These are
# deliberately NOT segment-controlled; the per-LoRA txtfusion mode drives them.
_TXTFUSION_RE = re.compile(r"(?:^|\.)diffusion_model\.txtfusion\.")

_MAX_HEADER_BYTES = 64 * 1024 * 1024
_cache = {}


def _read_safetensors_keys(path):
    """Return tensor names from a safetensors header without reading tensors."""
    with open(path, "rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ValueError("file too short, not a valid safetensors file")
        header_length = struct.unpack("<Q", length_bytes)[0]
        if not 0 < header_length <= _MAX_HEADER_BYTES:
            raise ValueError(f"abnormal safetensors header length: {header_length}")
        header = json.loads(handle.read(header_length).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not a JSON object")
    return [key for key in header if key != "__metadata__"]


def coverage_for_keys(keys):
    """Map raw LoRA tensor names to per-segment coverage."""
    blocks = set()
    txtfusion = 0
    other = 0
    for key in keys:
        match = _BLOCK_RE.search(str(key))
        if match:
            blocks.add(int(match.group(1)))
            continue
        if _TXTFUSION_RE.search(str(key)):
            txtfusion += 1
        else:
            other += 1

    segments = []
    for name, block_ids in KREA2_LAYER_RANGES:
        hit = sorted(block for block in block_ids if block in blocks)
        segments.append({"name": name, "blocks": list(block_ids), "hit_blocks": hit, "alive": bool(hit)})
    return {
        "segments": segments,
        "alive": [segment["alive"] for segment in segments],
        "blocks": sorted(blocks),
        "in_range_blocks": sorted(block for block in blocks if 0 <= block <= 27),
        "out_of_range_blocks": sorted(block for block in blocks if block > 27),
        "txtfusion_keys": txtfusion,
        "other_keys": other,
    }


def coverage_for_lora(lora_name):
    if not lora_name:
        return {"ok": False, "error": "no LoRA specified", "lora": lora_name}
    path = folder_paths.get_full_path("loras", lora_name)
    if not path or not os.path.isfile(path):
        return {"ok": False, "error": "LoRA file not found", "lora": lora_name}
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        stamp = 0
    cached = _cache.get(path)
    if cached and cached[0] == stamp:
        return cached[1]

    try:
        keys = _read_safetensors_keys(path)
    except Exception as error:  # noqa: BLE001 - surfaced to the UI as text
        result = {"ok": False, "error": f"read failed: {error}", "lora": lora_name}
        _cache[path] = (stamp, result)
        return result

    result = {"ok": True, "lora": lora_name, "raw_keys": len(keys), **coverage_for_keys(keys)}
    _cache[path] = (stamp, result)
    return result
