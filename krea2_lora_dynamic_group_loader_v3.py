"""Krea2-aware dynamic LoRA loader with per-group 12-range controls.

Unlike the generic V2 loader, this node filters Krea2 delta-LoRA tensors by
``diffusion_model.blocks.<n>`` before each patch operation.  A group therefore
has one normalised LoRA strength and twelve independent block-range multipliers.
"""

import copy
import re

import comfy.lora
import comfy.lora_convert

from .lora_dynamic_group_loader import DynamicGroupMixin
from .lora_power_normalized_loader import ANY_TYPE, FlexibleOptionalInputType


# Krea2 has 28 real DiT blocks (0..27).  This is deliberately separate from
# the Qwen text-encoder tap points (2..35) used by Conditioning Control.
KREA2_DIT_SEGMENT_VERSION = "krea2_dit_blocks_0_27_v1"
KREA2_LAYER_RANGES = (
    ("Subject placement, overall composition (blocks 0-1)", (0, 1)),
    ("Poses, large object shapes (blocks 2-3)", (2, 3)),
    ("Depth ordering, background, image layering (blocks 4-5)", (4, 5)),
    ("Body shapes, outfit silhouettes, object outlines (blocks 6-7)", (6, 7)),
    ("Dominant palette, overall fabric/metal/skin feel (blocks 8-9)", (8, 9)),
    ("Clothing structure, accessories, object parts (blocks 10-11)", (10, 11)),
    ("Faces, hands, signature local features (blocks 12-13)", (12, 13)),
    ("Art style, shading, mood, texture tendency (blocks 14-15)", (14, 15)),
    ("Patterns, hair strands, fabric, surface texture (blocks 16-17)", (16, 17)),
    ("Small-detail emphasis, image solidity (blocks 18-20)", (18, 19, 20)),
    ("Contour edges, ornaments, local fineness (blocks 21-23)", (21, 22, 23)),
    ("Final sharpness, grain, oversharpen/clutter risk (blocks 24-27)", (24, 25, 26, 27)),
)
_BLOCK_RE = re.compile(r"(?:^|\.)diffusion_model\.blocks\.(\d+)(?:\.|$)")


class Krea2LoraDynamicGroupNormalizedLoaderV3(DynamicGroupMixin):
    DESCRIPTION = (
        "Krea2-specific dynamic group LoRA loader: each group is normalized "
        "independently, then LoRA strength is controlled per segment across "
        "the 12 segments of the real Krea2 DiT blocks 0-27."
    )
    RETURN_TYPES = ("MODEL", "STRING", "LORA_STACK")
    RETURN_NAMES = ("MODEL", "Effect Notes", "LoRA Weight Record")
    FUNCTION = "load_loras"
    CATEGORY = "LoRA/Weight Management"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}, "optional": FlexibleOptionalInputType(ANY_TYPE), "hidden": {}}

    @staticmethod
    def _layer_weights(value):
        raw = value if isinstance(value, (list, tuple)) else []
        weights = []
        for index in range(len(KREA2_LAYER_RANGES)):
            try:
                weight = float(raw[index]) if index < len(raw) else 1.0
            except (TypeError, ValueError):
                weight = 1.0
            weights.append(max(0.0, min(10.0, weight)))
        return weights

    def _groups_from_value(self, value):
        groups = super()._groups_from_value(value)
        value_version = int(value.get("version", 0) or 0) if isinstance(value, dict) else 0
        supplied = value.get("groups") if isinstance(value, dict) and isinstance(value.get("groups"), list) else []
        raw_by_id = {str(item.get("id")): item for item in supplied if isinstance(item, dict)}
        current_mapping = isinstance(value, dict) and value.get("krea2_dit_segment_version") == KREA2_DIT_SEGMENT_VERSION
        for group in groups:
            # Old V3 JSON used a mistaken 0..35 block map. Reset those values
            # rather than silently reinterpreting them against blocks 0..27.
            raw_weights = raw_by_id.get(group["id"], {}).get("layer_weights") if current_mapping else None
            group["layer_weights"] = self._layer_weights(raw_weights)
            raw_lora = raw_by_id.get(group["id"], {})
            group["preset"] = str(raw_lora.get("preset", "Custom"))
            stored_presets = raw_lora.get("presets")
            group["presets"] = [str(item) for item in stored_presets] if isinstance(stored_presets, list) else [group["preset"]]
            try:
                group["preset_multiplier"] = max(0.0, min(10.0, float(raw_lora.get("preset_multiplier", 1.0))))
            except (TypeError, ValueError):
                group["preset_multiplier"] = 1.0
            # v9 and earlier non-custom presets already baked the multiplier
            # into layer_weights; keep old API data as-is so the backend does
            # not multiply again. The frontend migrates to v10 on load.
            if value_version < 10 and "Custom" not in group["presets"]:
                group["preset_multiplier"] = 1.0
            # Version 5 of the V3 canvas stored the first LoRA directly on a
            # group (lora/on/strength).  The current UI stores loras as an
            # array.  Accept both forms: otherwise a perfectly visible card
            # becomes an empty backend group and silently patches nothing.
            stored_loras = raw_lora.get("loras", [])
            if not isinstance(stored_loras, list):
                stored_loras = []
            if not stored_loras and raw_lora.get("lora") not in (None, "", "None", "NONE"):
                stored_loras = [raw_lora]
            group["loras"] = [
                {
                    "on": bool(item.get("on", True)),
                    "lora": item.get("lora"),
                    "strength": float(item.get("strength", 1.0) or 0.0),
                }
                for item in stored_loras
                if isinstance(item, dict) and item.get("lora") not in (None, "", "None", "NONE")
            ]
        return groups

    @staticmethod
    def _block_number(key):
        match = _BLOCK_RE.search(str(key))
        return int(match.group(1)) if match else None

    @classmethod
    def _split_loaded_patches(cls, loaded):
        """Split ComfyUI-parsed patches, never the raw safetensors tensors.

        ComfyUI needs the complete A/B pair and its key map before it can build
        a patch.  Splitting the raw LoRA first made many Krea2 pairs disappear.
        """
        by_block = {block: {} for block in range(28)}
        shared = {}
        for key, patch in loaded.items():
            block = cls._block_number(key)
            if block in by_block:
                by_block[block][key] = patch
            else:
                shared[key] = patch
        return by_block, shared

    def _apply_krea2_loras(self, base_model, groups, grouped):
        patched_model = base_model
        applied = {group["id"]: [] for group in groups}
        layer_hits = {group["id"]: [0] * len(KREA2_LAYER_RANGES) for group in groups}
        diagnostics = {"raw_keys": 0, "parsed_patches": 0, "accepted_patches": 0, "shared_patches": 0}
        # clone() copies patches, not modules, so the key map is stable across
        # this whole call.  Computed lazily so a no-op call stays free.
        key_map = None
        for group in groups:
            group_id = group["id"]
            for item in grouped[group_id]:
                if not item.get("on", True) or not item.get("lora"):
                    continue
                base_strength = float(item.get("normalized_strength", 0.0) or 0.0)
                if base_strength == 0.0:
                    continue
                lora, metadata = self._load_lora(item["lora"])
                diagnostics["raw_keys"] += len(lora)
                if key_map is None:
                    key_map = comfy.lora.model_lora_keys_unet(patched_model.model, {})
                converted = comfy.lora_convert.convert_lora(lora)
                loaded = comfy.lora.load_lora(converted, key_map)
                diagnostics["parsed_patches"] += len(loaded)
                by_block, shared = self._split_loaded_patches(loaded)
                diagnostics["shared_patches"] += len(shared)
                next_model = patched_model.clone()
                active_layers = []
                effect_multiplier = float(group.get("preset_multiplier", 1.0) or 0.0)
                for index, (_, block_ids) in enumerate(KREA2_LAYER_RANGES):
                    strength = base_strength * group["layer_weights"][index] * effect_multiplier
                    if strength == 0.0:
                        continue
                    layer_patches = {
                        key: patch
                        for block in block_ids
                        for key, patch in by_block[block].items()
                    }
                    if not layer_patches:
                        continue
                    accepted = next_model.add_patches(layer_patches, strength)
                    diagnostics["accepted_patches"] += len(accepted)
                    layer_hits[group_id][index] += 1
                    active_layers.append(index)
                # Krea2 LoRAs can also contain shared txtfusion/txtmlp patches.
                # Their multiplier follows the mean of the 12 controls, making
                # all-1 exactly equivalent to the normal loader and all-0 a
                # genuine bypass instead of leaving hidden patches active.
                shared_multiplier = (sum(group["layer_weights"]) / len(KREA2_LAYER_RANGES)) * effect_multiplier
                if shared and shared_multiplier != 0.0:
                    accepted = next_model.add_patches(shared, base_strength * shared_multiplier)
                    diagnostics["accepted_patches"] += len(accepted)
                if metadata:
                    next_model.set_attachments("lora_metadata", metadata)
                patched_model = next_model
                applied[group_id].append({**item, "applied_strength": base_strength, "effect_multiplier": effect_multiplier, "active_layers": active_layers})
        return patched_model, applied, layer_hits, diagnostics

    def load_loras(self, model, **kwargs):
        groups = self._groups_from_value(kwargs.get("dynamic_groups"))
        group_ids = {group["id"] for group in groups}
        grouped = {
            group["id"]: [
                {"key": f"{group['id']}_{index}", **item}
                for index, item in enumerate(group.get("loras", []))
            ]
            for group in groups
        }
        # Compatibility with old V3 workflows which stored every LoRA as a
        # separate dynamic widget. New V3 stores the entire card in one JSON
        # widget so LiteGraph never mistakes a widget for a graph slot.
        for key, value in kwargs.items():
            if not key.startswith("lora_") or not isinstance(value, dict):
                continue
            group_id, lora_name = value.get("group_id"), value.get("lora")
            if group_id in group_ids and not grouped[group_id] and lora_name and lora_name not in ("None", "NONE"):
                grouped[group_id].append(
                    {"key": key, "on": bool(value.get("on", True)), "lora": lora_name, "strength": float(value.get("strength", 1.0) or 0.0)}
                )

        overall = kwargs.get("dynamic_overall") if isinstance(kwargs.get("dynamic_overall"), dict) else {}
        overall_enabled = bool(overall.get("enabled", False))
        overall_target = float(overall.get("target", 1.5) or 0.0)
        settings = {}
        for group in groups:
            group_id = group["id"]
            scale = 1.0 if not group["normalized"] else self._get_scale(
                self._active_values(grouped[group_id]), group["target"], group["mode"]
            )
            settings[group_id] = {"target": group["target"], "mode": group["mode"], "scale": scale}
        overall_values = [
            float(item.get("strength", 0.0) or 0.0) * settings[group["id"]]["scale"]
            for group in groups if group["normalized"]
            for item in grouped[group["id"]]
            if item.get("on", True) and item.get("lora")
        ]
        total = sum(abs(value) for value in overall_values)
        overall_scale = overall_target / total if overall_enabled and total else 1.0
        for group in groups:
            for item in grouped[group["id"]]:
                raw = float(item["strength"])
                item["normalized_strength"] = raw if not group["normalized"] else raw * settings[group["id"]]["scale"] * overall_scale

        patched_model, applied, layer_hits, diagnostics = self._apply_krea2_loras(model, groups, grouped)
        active_count = sum(len(items) for items in applied.values())
        hit_count = sum(sum(hits) for hits in layer_hits.values())
        print(
            f"[Krea2 V3] applied_loras={active_count}, patched_segments={hit_count}, "
            f"raw_keys={diagnostics['raw_keys']}, parsed_patches={diagnostics['parsed_patches']}, "
            f"accepted_patches={diagnostics['accepted_patches']}, shared_patches={diagnostics['shared_patches']}"
        )
        stack = {
            "version": 7,
            "krea2_dit_segment_version": KREA2_DIT_SEGMENT_VERSION,
            "base_model": model,
            "dynamic_groups": copy.deepcopy(groups),
            "groups": grouped,
            "krea2_layer_ranges": [name for name, _ in KREA2_LAYER_RANGES],
            "loader_settings": {"groups": settings, "overall_enabled": overall_enabled, "overall_target": overall_target, "overall_scale": overall_scale},
        }
        lines = ["Effect: Krea2 LoRA dynamic group normalization + 12-segment control over the real DiT blocks 0-27.", f"Overall normalization: {'on' if overall_enabled else 'off'}, target {overall_target:.3f}"]
        for group in groups:
            group_id = group["id"]
            before, after, _, _ = self._group_stats(grouped[group_id], "strength", "normalized_strength")
            multiplier = float(group.get("preset_multiplier", 1.0) or 0.0)
            effective = [weight * multiplier for weight in group["layer_weights"]]
            changed = [f"{KREA2_LAYER_RANGES[index][0]}={weight:.2f}" for index, weight in enumerate(effective) if weight != 1.0]
            lines.append(f"{group['title']}: {before:.3f} -> {after:.3f}, effect multiplier {multiplier:.2f}, applied {len(applied[group_id])}; " + ("; ".join(changed) if changed else "all 12 segments effectively 1.00"))
            lines.append("  hits: " + ", ".join(f"{KREA2_LAYER_RANGES[index][0]}x{count}" for index, count in enumerate(layer_hits[group_id]) if count) or "no Krea2 blocks keys")
        return patched_model, "\n".join(lines), stack


NODE_CLASS_MAPPINGS = {"Krea2LoraDynamicGroupNormalizedLoaderV3": Krea2LoraDynamicGroupNormalizedLoaderV3}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2LoraDynamicGroupNormalizedLoaderV3": "Yeban - Krea2 Layered LoRA Loader"}
