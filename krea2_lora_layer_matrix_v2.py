"""Krea2 LoRA layer-matrix loader and post adjuster.

This V2 pair stores one functional group containing multiple LoRAs.  Each LoRA
has its own 12 Krea2 DiT segment weights, while the post adjuster scales whole
groups from the saved stack.
"""

import copy
import json

from .krea2_lora_dynamic_group_loader_v3 import (
    KREA2_DIT_SEGMENT_VERSION,
    KREA2_LAYER_RANGES,
    Krea2LoraDynamicGroupNormalizedLoaderV3,
)
from .lora_power_normalized_loader import ANY_TYPE, FlexibleOptionalInputType


DEFAULT_KREA2_GROUPS = (
    {"id": "photography", "title": "Photography"},
)

KREA2_FUNCTIONAL_SCHEMA_VERSION = 1
KREA2_FUNCTIONAL_SCHEMA_VERSION_V2 = 2
KREA2_FUNCTIONAL_AREAS = (
    ("Composition & Form", (0, 1)),
    ("Subject Features", (2, 3)),
    ("Style & Brushwork", (4, 5)),
    ("Color & Lighting", (6, 7)),
    ("Material & Texture", (8, 9)),
    ("Detail Quality", (10, 11)),
)

MATRIX_MODE_SINGLE_OWNER = "single_owner"
MATRIX_MODE_WEIGHTED_MIX = "weighted_mix"
MATRIX_MODES = {MATRIX_MODE_SINGLE_OWNER, MATRIX_MODE_WEIGHTED_MIX}

TXTFUSION_MODE_AVERAGE = "average"
TXTFUSION_MODE_OFF = "off"
TXTFUSION_MODE_FULL = "full"
TXTFUSION_MODES = {
    TXTFUSION_MODE_AVERAGE,
    TXTFUSION_MODE_OFF,
    TXTFUSION_MODE_FULL,
}


def _safe_id(value, fallback):
    text = str(value or fallback).strip()
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in text) or fallback


class Krea2LayerMatrixMixin(Krea2LoraDynamicGroupNormalizedLoaderV3):
    @staticmethod
    def _txtfusion_mode(value):
        mode = str(value or TXTFUSION_MODE_AVERAGE).strip().lower()
        return mode if mode in TXTFUSION_MODES else TXTFUSION_MODE_AVERAGE

    @classmethod
    def _txtfusion_multiplier(cls, item):
        mode = cls._txtfusion_mode(item.get("txtfusion_mode"))
        if mode == TXTFUSION_MODE_OFF:
            return 0.0
        if mode == TXTFUSION_MODE_FULL:
            return 1.0
        return sum(item["layer_weights"]) / len(KREA2_LAYER_RANGES)

    @classmethod
    def _matrix_groups_from_value(cls, value):
        raw_groups = value.get("groups") if isinstance(value, dict) else None
        raw_groups = raw_groups if isinstance(raw_groups, list) else DEFAULT_KREA2_GROUPS
        groups, used = [], set()
        for group_index, raw_group in enumerate(raw_groups):
            if not isinstance(raw_group, dict):
                continue
            group_id = _safe_id(raw_group.get("id"), f"group_{group_index + 1}")
            if group_id in used:
                continue
            used.add(group_id)
            raw_loras = raw_group.get("loras") if isinstance(raw_group.get("loras"), list) else []
            loras = []
            for lora_index, raw_lora in enumerate(raw_loras):
                if not isinstance(raw_lora, dict):
                    continue
                lora_name = raw_lora.get("lora")
                if lora_name in (None, "", "None", "NONE"):
                    continue
                try:
                    strength = float(raw_lora.get("strength", 1.0) or 0.0)
                except (TypeError, ValueError):
                    strength = 1.0
                item = {
                    "id": _safe_id(raw_lora.get("id"), f"lora_{lora_index + 1}"),
                    "visual_index": int(raw_lora.get("visual_index", lora_index) or 0),
                    "on": bool(raw_lora.get("on", True)),
                    "lora": lora_name,
                    "strength": strength,
                    "layer_weights": cls._layer_weights(raw_lora.get("layer_weights")),
                    "txtfusion_mode": cls._txtfusion_mode(raw_lora.get("txtfusion_mode")),
                }
                for field in ("normalized_strength", "input_strength", "post_strength"):
                    if field in raw_lora:
                        try:
                            item[field] = float(raw_lora.get(field) or 0.0)
                        except (TypeError, ValueError):
                            item[field] = 0.0
                loras.append(item)
            groups.append(
                {
                    "id": group_id,
                    "title": str(raw_group.get("title") or f"Group {group_index + 1}").strip() or group_id,
                    "loras": loras,
                }
            )
        return groups or [copy.deepcopy(group) for group in DEFAULT_KREA2_GROUPS]

    @staticmethod
    def _functional_weights(value):
        raw = value if isinstance(value, (list, tuple)) else []
        weights = []
        for index in range(len(KREA2_FUNCTIONAL_AREAS)):
            try:
                weight = float(raw[index]) if index < len(raw) else 1.0
            except (TypeError, ValueError):
                weight = 1.0
            weights.append(max(0.0, min(10.0, weight)))
        return weights

    @classmethod
    def _expand_functional_weights(cls, value):
        functional_weights = cls._functional_weights(value)
        layer_weights = [1.0] * len(KREA2_LAYER_RANGES)
        for functional_index, (_, segment_indexes) in enumerate(KREA2_FUNCTIONAL_AREAS):
            for segment_index in segment_indexes:
                layer_weights[segment_index] = functional_weights[functional_index]
        return layer_weights

    @classmethod
    def _functional_groups_from_value(cls, value):
        source = copy.deepcopy(value) if isinstance(value, dict) else {}
        raw_groups = source.get("groups")
        if not isinstance(raw_groups, list):
            raw_groups = [copy.deepcopy(group) for group in DEFAULT_KREA2_GROUPS]
            source["groups"] = raw_groups
        for group_index, raw_group in enumerate(raw_groups):
            if not isinstance(raw_group, dict):
                continue
            raw_group["id"] = _safe_id(
                raw_group.get("id"), f"group_{group_index + 1}"
            )
            for lora_index, raw_lora in enumerate(raw_group.get("loras", [])):
                if not isinstance(raw_lora, dict):
                    continue
                raw_lora["id"] = _safe_id(
                    raw_lora.get("id"), f"lora_{lora_index + 1}"
                )
                functional_weights = cls._functional_weights(raw_lora.get("functional_weights"))
                raw_lora["functional_weights"] = functional_weights
                raw_lora["layer_weights"] = cls._expand_functional_weights(functional_weights)
        groups = cls._matrix_groups_from_value(source)
        for group in groups:
            raw_group = next(
                (
                    item
                    for item in raw_groups
                    if isinstance(item, dict)
                    and _safe_id(item.get("id"), "") == group["id"]
                ),
                {},
            )
            raw_loras = raw_group.get("loras", []) if isinstance(raw_group, dict) else []
            for item in group.get("loras", []):
                raw_lora = next(
                    (
                        candidate
                        for candidate in raw_loras
                        if isinstance(candidate, dict)
                        and candidate.get("lora") == item.get("lora")
                        and _safe_id(candidate.get("id"), "") == item.get("id")
                    ),
                    {},
                )
                item["functional_weights"] = cls._functional_weights(
                    raw_lora.get("functional_weights")
                )
                item["layer_weights"] = cls._expand_functional_weights(
                    item["functional_weights"]
                )
        return groups

    @staticmethod
    def _functional_matrix_mode(value, default=MATRIX_MODE_WEIGHTED_MIX):
        mode = value.get("matrix_mode") if isinstance(value, dict) else None
        mode = str(mode or default).strip().lower()
        return mode if mode in MATRIX_MODES else default

    @classmethod
    def _functional_groups_for_mode(cls, value, mode):
        # Kept as a compatibility entry point for workflow data written by the
        # first V2 revision.  Matrix values are never rewritten: one area may
        # be unassigned or shared by any number of LoRAs.
        return cls._functional_groups_from_value(value)

    @staticmethod
    def _config_number(value):
        try:
            return f"{float(value):.6f}"
        except (TypeError, ValueError):
            return "0.000000"

    @classmethod
    def _functional_config_payload(cls, mode, groups):
        return {
            "matrix_mode": mode,
            "groups": [
                {
                    "id": group.get("id", ""),
                    "title": group.get("title", ""),
                    "loras": [
                        {
                            "id": item.get("id", ""),
                            "visual_index": int(item.get("visual_index", 0) or 0),
                            "on": bool(item.get("on", True)),
                            "lora": item.get("lora") or "",
                            "strength": cls._config_number(item.get("strength", 0.0)),
                            "txtfusion_mode": cls._txtfusion_mode(
                                item.get("txtfusion_mode")
                            ),
                            "functional_weights": [
                                cls._config_number(weight)
                                for weight in item.get("functional_weights", [])
                            ],
                        }
                        for item in group.get("loras", [])
                    ],
                }
                for group in groups
            ],
        }

    @classmethod
    def _payload_hash(cls, payload):
        encoded = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        value = 2166136261
        for byte in encoded:
            value ^= byte
            value = (value * 16777619) & 0xFFFFFFFF
        return f"{value:08x}"

    @classmethod
    def _functional_config_hash(cls, mode, groups):
        return cls._payload_hash(cls._functional_config_payload(mode, groups))

    @staticmethod
    def _functional_post_scales(value):
        raw = value if isinstance(value, (list, tuple)) else []
        scales = []
        for index in range(len(KREA2_FUNCTIONAL_AREAS)):
            try:
                scale = float(raw[index]) if index < len(raw) else 1.0
            except (TypeError, ValueError):
                scale = 1.0
            scales.append(max(0.0, min(10.0, scale)))
        return scales

    @classmethod
    def _functional_execution_snapshot(cls, mode, groups):
        config_hash = cls._functional_config_hash(mode, groups)
        group_states = []
        effective_matrix = []
        for group in groups:
            rows = []
            active_lora_ids = set()
            for functional_index, (area_name, _) in enumerate(
                KREA2_FUNCTIONAL_AREAS
            ):
                assignments = []
                effective_total = 0.0
                for item in group.get("loras", []):
                    assignment = float(
                        item.get("functional_weights", [0.0] * 6)[functional_index]
                    )
                    enabled = bool(item.get("on", True) and item.get("lora"))
                    strength = float(item.get("normalized_strength", item.get("strength", 0.0)) or 0.0)
                    effective = assignment * strength if enabled else 0.0
                    if effective != 0.0:
                        active_lora_ids.add(item.get("id", ""))
                    effective_total += effective
                    if assignment != 0.0:
                        assignments.append(
                            {
                                "lora_id": item.get("id", ""),
                                "lora": item.get("lora") or "",
                                "assignment_weight": assignment,
                                "top_strength": strength,
                                "effective_weight": effective,
                                "enabled": enabled,
                            }
                        )
                rows.append(
                    {
                        "area": area_name,
                        "effective_total": effective_total,
                        "assignments": assignments,
                    }
                )
            enabled = bool(active_lora_ids)
            group_states.append(
                {
                    "group_id": group.get("id", ""),
                    "group_title": group.get("title", ""),
                    "state": "enabled" if enabled else "disabled",
                    "enabled": enabled,
                    "lora_count": len(group.get("loras", [])),
                    "active_lora_count": len(active_lora_ids),
                }
            )
            effective_matrix.append(
                {
                    "group_id": group.get("id", ""),
                    "group_title": group.get("title", ""),
                    "rows": rows,
                }
            )
        return {
            "schema_version": 1,
            "matrix_mode": mode,
            "config_hash": config_hash,
            "group_states": group_states,
            "effective_matrix": effective_matrix,
            "functional_area_semantics": "empirical_operational_ranges",
        }

    def _apply_matrix_loras(self, base_model, groups, strength_field):
        patched_model = base_model
        applied = {group["id"]: [] for group in groups}
        layer_hits = {group["id"]: [0] * len(KREA2_LAYER_RANGES) for group in groups}
        diagnostics = {"raw_keys": 0, "parsed_patches": 0, "accepted_patches": 0, "shared_patches": 0}
        # ModelPatcher.clone() copies the patch list, not the module tree, so the
        # unet key map is identical for every LoRA in this call.  Computing it
        # once avoids re-walking the whole state_dict per LoRA.
        key_map = None
        for group in groups:
            group_id = group["id"]
            for item in group.get("loras", []):
                if not item.get("on", True) or not item.get("lora"):
                    continue
                base_strength = float(item.get(strength_field, item.get("strength", 0.0)) or 0.0)
                if base_strength == 0.0:
                    continue
                lora, metadata = self._load_lora(item["lora"])
                diagnostics["raw_keys"] += len(lora)
                if key_map is None:
                    key_map = self._model_key_map(patched_model)
                converted = self._convert_lora(lora)
                loaded = self._load_converted_lora(converted, key_map)
                diagnostics["parsed_patches"] += len(loaded)
                by_block, shared = self._split_loaded_patches(loaded)
                diagnostics["shared_patches"] += len(shared)
                next_model = patched_model.clone()
                active_layers = []
                for index, (_, block_ids) in enumerate(KREA2_LAYER_RANGES):
                    strength = base_strength * float(item["layer_weights"][index])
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
                shared_multiplier = self._txtfusion_multiplier(item)
                if shared and shared_multiplier != 0.0:
                    accepted = next_model.add_patches(shared, base_strength * shared_multiplier)
                    diagnostics["accepted_patches"] += len(accepted)
                if metadata:
                    next_model.set_attachments("lora_metadata", metadata)
                patched_model = next_model
                applied[group_id].append({**item, "applied_strength": base_strength, "active_layers": active_layers})
        return patched_model, applied, layer_hits, diagnostics

    @staticmethod
    def _model_key_map(model):
        import comfy.lora

        return comfy.lora.model_lora_keys_unet(model.model, {})

    @staticmethod
    def _convert_lora(lora):
        import comfy.lora_convert

        return comfy.lora_convert.convert_lora(lora)

    @staticmethod
    def _load_converted_lora(converted, key_map):
        import comfy.lora

        return comfy.lora.load_lora(converted, key_map)


class Krea2LoraLayerMatrixLoaderV2(Krea2LayerMatrixMixin):
    DESCRIPTION = "Krea2 layered LoRA matrix loader V2: matrix-controls multiple LoRAs' 12-segment occupancy weights inside one group."
    RETURN_TYPES = ("MODEL", "STRING", "LORA_STACK")
    RETURN_NAMES = ("MODEL", "Effect Notes", "LoRA Weight Record")
    FUNCTION = "load_loras"
    CATEGORY = "LoRA/Weight Management"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}, "optional": FlexibleOptionalInputType(ANY_TYPE), "hidden": {}}

    def load_loras(self, model, **kwargs):
        groups = self._matrix_groups_from_value(kwargs.get("dynamic_groups"))
        for group in groups:
            for item in group.get("loras", []):
                item["normalized_strength"] = float(item.get("strength", 0.0) or 0.0)
        patched_model, applied, layer_hits, diagnostics = self._apply_matrix_loras(model, groups, "normalized_strength")
        print(
            f"[Krea2 Matrix V2] applied_loras={sum(len(items) for items in applied.values())}, "
            f"patched_segments={sum(sum(hits) for hits in layer_hits.values())}, "
            f"raw_keys={diagnostics['raw_keys']}, parsed_patches={diagnostics['parsed_patches']}, "
            f"accepted_patches={diagnostics['accepted_patches']}, shared_patches={diagnostics['shared_patches']}"
        )
        stack = {
            "version": 2,
            "kind": "krea2_layer_matrix_v2",
            "krea2_dit_segment_version": KREA2_DIT_SEGMENT_VERSION,
            "base_model": model,
            "dynamic_groups": copy.deepcopy(groups),
            "groups": copy.deepcopy(groups),
            "krea2_layer_ranges": [name for name, _ in KREA2_LAYER_RANGES],
        }
        lines = ["Effect: Krea2 layered LoRA matrix loader V2."]
        for group in groups:
            total = sum(abs(float(item.get("normalized_strength", 0.0) or 0.0)) for item in group.get("loras", []) if item.get("on", True))
            mode_counts = {
                mode: sum(
                    1
                    for item in group.get("loras", [])
                    if item.get("on", True) and self._txtfusion_mode(item.get("txtfusion_mode")) == mode
                )
                for mode in TXTFUSION_MODES
            }
            lines.append(
                f"{group['title']}: total weight {total:.3f}, applied {len(applied[group['id']])} LoRA(s); "
                f"TextFusion auto-average {mode_counts[TXTFUSION_MODE_AVERAGE]} / "
                f"off {mode_counts[TXTFUSION_MODE_OFF]} / "
                f"full {mode_counts[TXTFUSION_MODE_FULL]}"
            )
        return patched_model, "\n".join(lines), stack


class Krea2LoraFunctionalMatrixLoaderV1(Krea2LoraLayerMatrixLoaderV2):
    DESCRIPTION = (
        "Krea2 six-zone LoRA matrix loader: keeps the multi-LoRA controls on "
        "top and drives each LoRA through six coarse effect tendencies, "
        "with no normalization."
    )

    def load_loras(self, model, **kwargs):
        groups = self._functional_groups_from_value(kwargs.get("dynamic_groups"))
        for group in groups:
            for item in group.get("loras", []):
                item["normalized_strength"] = float(item.get("strength", 0.0) or 0.0)
        patched_model, applied, layer_hits, diagnostics = self._apply_matrix_loras(
            model, groups, "normalized_strength"
        )
        print(
            f"[Krea2 Functional Matrix V1] applied_loras={sum(len(items) for items in applied.values())}, "
            f"patched_segments={sum(sum(hits) for hits in layer_hits.values())}, "
            f"raw_keys={diagnostics['raw_keys']}, parsed_patches={diagnostics['parsed_patches']}, "
            f"accepted_patches={diagnostics['accepted_patches']}, shared_patches={diagnostics['shared_patches']}"
        )
        stack = {
            "version": 3,
            "kind": "krea2_layer_matrix_v2",
            "functional_schema_version": KREA2_FUNCTIONAL_SCHEMA_VERSION,
            "krea2_dit_segment_version": KREA2_DIT_SEGMENT_VERSION,
            "base_model": model,
            "dynamic_groups": copy.deepcopy(groups),
            "groups": copy.deepcopy(groups),
            "krea2_layer_ranges": [name for name, _ in KREA2_LAYER_RANGES],
            "krea2_functional_areas": [
                {
                    "name": name,
                    "segments": list(segment_indexes),
                    "blocks": [
                        block
                        for segment_index in segment_indexes
                        for block in KREA2_LAYER_RANGES[segment_index][1]
                    ],
                }
                for name, segment_indexes in KREA2_FUNCTIONAL_AREAS
            ],
        }
        lines = ["Effect: Krea2 six-zone LoRA matrix loader (zone names describe effect tendencies)."]
        for group in groups:
            total = sum(
                abs(float(item.get("normalized_strength", 0.0) or 0.0))
                for item in group.get("loras", [])
                if item.get("on", True)
            )
            lines.append(
                f"{group['title']}: total weight {total:.3f}, "
                f"applied {len(applied[group['id']])} LoRA(s)"
            )
        return patched_model, "\n".join(lines), stack


class Krea2LoraFunctionalMatrixLoaderV2(Krea2LoraFunctionalMatrixLoaderV1):
    DESCRIPTION = (
        "Krea2 six-zone LoRA loader V2: the free matrix lets zero, one, or "
        "several LoRAs share each zone; no normalization. New LoRAs get "
        "their six-zone weights initialized to zero by the frontend."
    )

    def load_loras(self, model, **kwargs):
        value = kwargs.get("dynamic_groups")
        mode = MATRIX_MODE_WEIGHTED_MIX
        groups = self._functional_groups_for_mode(value, mode)
        for group in groups:
            for item in group.get("loras", []):
                item["normalized_strength"] = float(
                    item.get("strength", 0.0) or 0.0
                )
        patched_model, applied, layer_hits, diagnostics = self._apply_matrix_loras(
            model, groups, "normalized_strength"
        )
        snapshot = self._functional_execution_snapshot(mode, groups)
        config_hash = snapshot["config_hash"]
        print(
            f"[Krea2 Functional Matrix V2] mode={mode}, config_hash={config_hash}, "
            f"applied_loras={sum(len(items) for items in applied.values())}, "
            f"patched_segments={sum(sum(hits) for hits in layer_hits.values())}, "
            f"raw_keys={diagnostics['raw_keys']}, parsed_patches={diagnostics['parsed_patches']}, "
            f"accepted_patches={diagnostics['accepted_patches']}, shared_patches={diagnostics['shared_patches']}"
        )
        stack = {
            "version": 4,
            "kind": "krea2_layer_matrix_v2",
            "functional_schema_version": KREA2_FUNCTIONAL_SCHEMA_VERSION_V2,
            "matrix_mode": mode,
            "config_hash": config_hash,
            "execution_snapshot": copy.deepcopy(snapshot),
            "krea2_dit_segment_version": KREA2_DIT_SEGMENT_VERSION,
            "base_model": model,
            "dynamic_groups": copy.deepcopy(groups),
            "groups": copy.deepcopy(groups),
            "krea2_layer_ranges": [name for name, _ in KREA2_LAYER_RANGES],
            "krea2_functional_areas": [
                {
                    "name": name,
                    "segments": list(segment_indexes),
                    "blocks": [
                        block
                        for segment_index in segment_indexes
                        for block in KREA2_LAYER_RANGES[segment_index][1]
                    ],
                }
                for name, segment_indexes in KREA2_FUNCTIONAL_AREAS
            ],
        }
        lines = [
            f"Effect: Krea2 six-zone LoRA loader V2; mode free matrix; execution config {config_hash}.",
            "Formula: effective weight = matrix assignment x top LoRA multiplier; no normalization.",
            "Rule: each zone may hold zero, one, or multiple LoRAs; sibling weights are never auto-cleared.",
            "Note: the six zone names are empirically derived operational tendencies, not official model semantics.",
        ]
        for group, state in zip(groups, snapshot["group_states"]):
            lines.append(
                f"{group['title']}: {state['state']}, "
                f"active LoRA {state['active_lora_count']}/{state['lora_count']}, "
                f"applied {len(applied[group['id']])} LoRA(s)"
            )
        result = (patched_model, "\n".join(lines), stack)
        return {
            "ui": {
                "krea2_matrix_execution": [
                    json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
                ]
            },
            "result": result,
        }


class Krea2LoraLayerMatrixPostAdjusterV2(Krea2LayerMatrixMixin):
    DESCRIPTION = "Reads a Krea2 layered LoRA matrix weight record and reapplies it with group toggles and total weights."
    RETURN_TYPES = ("MODEL", "STRING", "LORA_STACK")
    RETURN_NAMES = ("MODEL", "Effect Notes", "LoRA Weight Record")
    FUNCTION = "adjust_loras"
    CATEGORY = "LoRA/Weight Management"

    @classmethod
    def INPUT_TYPES(cls):
        optional = FlexibleOptionalInputType(
            ANY_TYPE,
            {
                f"lora_weight_record{i}": ("LORA_STACK",)
                for i in range(2, 9)
            },
        )
        return {
            "required": {"model": ("MODEL",), "lora_weight_record": ("LORA_STACK",)},
            "optional": optional,
            "hidden": {},
        }

    def _merge_input_stacks(self, stacks):
        matrix_stacks = [stack for stack in stacks if isinstance(stack, dict) and stack.get("kind") == "krea2_layer_matrix_v2"]
        merged_groups = []
        used_group_ids = set()
        for stack_index, stack in enumerate(matrix_stacks, start=1):
            groups = self._matrix_groups_from_value({"groups": stack.get("groups") or stack.get("dynamic_groups")})
            for group in groups:
                if not group.get("loras"):
                    continue
                base_id = _safe_id(group.get("id"), f"group_{stack_index}")
                group_id = base_id
                suffix = 2
                while group_id in used_group_ids:
                    group_id = f"{base_id}_{suffix}"
                    suffix += 1
                used_group_ids.add(group_id)
                copied = copy.deepcopy(group)
                copied["id"] = group_id
                if group_id != base_id:
                    copied["title"] = f"{copied['title']} {stack_index}"
                for lora_index, item in enumerate(copied.get("loras", []), start=1):
                    item["id"] = _safe_id(item.get("id"), f"lora_{stack_index}_{lora_index}")
                    if "normalized_strength" not in item:
                        item["normalized_strength"] = float(item.get("strength", 0.0) or 0.0)
                merged_groups.append(copied)
        base_model = next((stack.get("base_model") for stack in matrix_stacks if stack.get("base_model") is not None), None)
        return matrix_stacks, merged_groups, base_model

    def adjust_loras(self, model, lora_weight_record, **kwargs):
        stacks, groups, merged_base_model = self._merge_input_stacks(
            [lora_weight_record] + [kwargs.get(f"lora_weight_record{i}") for i in range(2, 9)]
        )
        if not stacks:
            return (model, "Connect the LoRA Weight Record output of the Krea2 layered LoRA matrix loader V2.", lora_weight_record)
        settings = {}
        for group in groups:
            value = kwargs.get(f"dynamic_post_{group['id']}") if isinstance(kwargs.get(f"dynamic_post_{group['id']}"), dict) else {}
            enabled = bool(value.get("enabled", True))
            scale = float(value.get("scale", 1.0) or 0.0)
            settings[group["id"]] = {"enabled": enabled, "scale": scale}
            for item in group.get("loras", []):
                source = float(item.get("post_strength", item.get("normalized_strength", item.get("strength", 0.0))) or 0.0)
                item["input_strength"] = source
                item["post_strength"] = source * scale if enabled else 0.0
        base_model = merged_base_model or model
        patched_model, applied, _, _ = self._apply_matrix_loras(base_model, groups, "post_strength")
        next_stack = {key: copy.deepcopy(value) for key, value in stacks[0].items() if key not in ("base_model", "groups", "dynamic_groups")}
        next_stack.update(
            {
                "base_model": base_model,
                "dynamic_groups": copy.deepcopy(groups),
                "groups": copy.deepcopy(groups),
                "post_settings": {"groups": settings},
                "merged_from": len(stacks),
            }
        )
        lines = [f"Effect: Krea2 layered LoRA matrix post-adjust V2; received {len(stacks)} weight record(s)."]
        for group in groups:
            before = sum(abs(float(item.get("input_strength", 0.0) or 0.0)) for item in group.get("loras", []))
            after = sum(abs(float(item.get("post_strength", 0.0) or 0.0)) for item in group.get("loras", []))
            lines.append(f"{group['title']}: {before:.3f} -> {after:.3f}, applied {len(applied[group['id']])} LoRA(s)")
        return patched_model, "\n".join(lines), next_stack


class Krea2LoraFunctionalMatrixPostAdjusterV3(Krea2LoraLayerMatrixPostAdjusterV2):
    DESCRIPTION = (
        "Reads a Krea2 LoRA matrix weight record and reapplies it with group "
        "master multiplier and six area multipliers; no normalization, "
        "all multipliers default to 1."
    )

    @classmethod
    def _post_snapshot(cls, groups, settings, config_hash):
        group_states = []
        effective_matrix = []
        for group in groups:
            group_setting = settings[group["id"]]
            rows = []
            active_lora_ids = set()
            for area_index, (area_name, segment_indexes) in enumerate(
                KREA2_FUNCTIONAL_AREAS
            ):
                assignments = []
                segment_totals = [0.0 for _ in segment_indexes]
                for item in group.get("loras", []):
                    source_weights = item.get(
                        "input_layer_weights", item.get("layer_weights", [])
                    )
                    post_weights = item.get("layer_weights", [])
                    input_strength = float(item.get("input_strength", 0.0) or 0.0)
                    post_strength = float(item.get("post_strength", 0.0) or 0.0)
                    enabled = bool(item.get("on", True) and item.get("lora"))
                    input_area = sum(
                        float(source_weights[index]) for index in segment_indexes
                    ) / len(segment_indexes)
                    post_area = sum(
                        float(post_weights[index]) for index in segment_indexes
                    ) / len(segment_indexes)
                    segment_effective = [
                        post_strength * float(post_weights[index])
                        if enabled
                        else 0.0
                        for index in segment_indexes
                    ]
                    for local_index, effective in enumerate(segment_effective):
                        segment_totals[local_index] += effective
                    effective = sum(segment_effective) / len(segment_effective)
                    if effective != 0.0:
                        active_lora_ids.add(item.get("id", ""))
                    if input_area != 0.0 or post_area != 0.0:
                        assignments.append(
                            {
                                "lora_id": item.get("id", ""),
                                "lora": item.get("lora") or "",
                                "input_assignment_weight": input_area,
                                "area_scale": group_setting["functional_scales"][area_index],
                                "post_assignment_weight": post_area,
                                "input_strength": input_strength,
                                "post_strength": post_strength,
                                "effective_weight": effective,
                                "segment_effective_weights": segment_effective,
                                "enabled": enabled,
                            }
                        )
                rows.append(
                    {
                        "area": area_name,
                        "area_scale": group_setting["functional_scales"][area_index],
                        "effective_total": sum(segment_totals) / len(segment_totals),
                        "segment_effective_totals": segment_totals,
                        "assignments": assignments,
                    }
                )
            enabled = bool(active_lora_ids)
            group_states.append(
                {
                    "group_id": group["id"],
                    "group_title": group["title"],
                    "state": "enabled" if enabled else "disabled",
                    "enabled": enabled,
                    "group_enabled": group_setting["enabled"],
                    "group_scale": group_setting["scale"],
                    "active_lora_count": len(active_lora_ids),
                    "lora_count": len(group.get("loras", [])),
                }
            )
            effective_matrix.append(
                {
                    "group_id": group["id"],
                    "group_title": group["title"],
                    "rows": rows,
                }
            )
        return {
            "schema_version": 1,
            "kind": "krea2_functional_post_v3",
            "config_hash": config_hash,
            "group_states": group_states,
            "effective_matrix": effective_matrix,
            "functional_area_semantics": "empirical_operational_ranges",
        }

    @classmethod
    def _post_config_hash(cls, groups, settings):
        payload = {
            "kind": "krea2_functional_post_v3",
            "groups": [
                {
                    "id": group["id"],
                    "loras": [
                        {
                            "id": item.get("id", ""),
                            "lora": item.get("lora") or "",
                            "on": bool(item.get("on", True)),
                            "input_strength": cls._config_number(
                                item.get("input_strength", 0.0)
                            ),
                            "input_layer_weights": [
                                cls._config_number(weight)
                                for weight in item.get("input_layer_weights", [])
                            ],
                        }
                        for item in group.get("loras", [])
                    ],
                    "enabled": settings[group["id"]]["enabled"],
                    "scale": cls._config_number(settings[group["id"]]["scale"]),
                    "functional_scales": [
                        cls._config_number(scale)
                        for scale in settings[group["id"]]["functional_scales"]
                    ],
                }
                for group in groups
            ],
        }
        return cls._payload_hash(payload)

    def adjust_loras(self, model, lora_weight_record, **kwargs):
        stacks, groups, merged_base_model = self._merge_input_stacks(
            [lora_weight_record]
            + [kwargs.get(f"lora_weight_record{i}") for i in range(2, 9)]
        )
        if not stacks:
            return (
                model,
                "Connect the LoRA Weight Record output of a Krea2 LoRA matrix loader.",
                lora_weight_record,
            )
        settings = {}
        for group in groups:
            key = f"dynamic_post_{group['id']}"
            value = kwargs.get(key) if isinstance(kwargs.get(key), dict) else {}
            enabled = bool(value.get("enabled", True))
            try:
                scale = max(0.0, float(value.get("scale", 1.0) or 0.0))
            except (TypeError, ValueError):
                scale = 1.0
            functional_scales = self._functional_post_scales(
                value.get("functional_scales")
            )
            settings[group["id"]] = {
                "enabled": enabled,
                "scale": scale,
                "functional_scales": functional_scales,
            }
            for item in group.get("loras", []):
                source = float(
                    item.get(
                        "post_strength",
                        item.get(
                            "normalized_strength", item.get("strength", 0.0)
                        ),
                    )
                    or 0.0
                )
                input_layer_weights = [
                    float(weight) for weight in item.get("layer_weights", [])
                ]
                post_layer_weights = list(input_layer_weights)
                for area_index, (_, segment_indexes) in enumerate(
                    KREA2_FUNCTIONAL_AREAS
                ):
                    for segment_index in segment_indexes:
                        post_layer_weights[segment_index] *= functional_scales[
                            area_index
                        ]
                item["input_strength"] = source
                item["post_strength"] = source * scale if enabled else 0.0
                item["input_layer_weights"] = input_layer_weights
                item["functional_post_scales"] = list(functional_scales)
                item["layer_weights"] = post_layer_weights
                item["input_functional_weights"] = [
                    sum(input_layer_weights[index] for index in segment_indexes)
                    / len(segment_indexes)
                    for _, segment_indexes in KREA2_FUNCTIONAL_AREAS
                ]
                item["post_functional_weights"] = [
                    sum(post_layer_weights[index] for index in segment_indexes)
                    / len(segment_indexes)
                    for _, segment_indexes in KREA2_FUNCTIONAL_AREAS
                ]
        config_hash = self._post_config_hash(groups, settings)
        snapshot = self._post_snapshot(groups, settings, config_hash)
        base_model = merged_base_model or model
        patched_model, applied, _, _ = self._apply_matrix_loras(
            base_model, groups, "post_strength"
        )
        next_stack = {
            key: copy.deepcopy(value)
            for key, value in stacks[0].items()
            if key not in ("base_model", "groups", "dynamic_groups")
        }
        next_stack.update(
            {
                "version": 5,
                "base_model": base_model,
                "dynamic_groups": copy.deepcopy(groups),
                "groups": copy.deepcopy(groups),
                "functional_post_schema_version": 1,
                "functional_post_settings": {"groups": copy.deepcopy(settings)},
                "config_hash": config_hash,
                "execution_snapshot": copy.deepcopy(snapshot),
                "merged_from": len(stacks),
            }
        )
        lines = [
            f"Effect: Krea2 six-zone LoRA post-adjuster V3; received {len(stacks)} weight record(s); execution config {config_hash}.",
            "Formula: final effective weight = matrix value x top multiplier x group master multiplier x zone multiplier; no normalization.",
        ]
        for group in groups:
            setting = settings[group["id"]]
            scales = " / ".join(
                f"{name} {setting['functional_scales'][index]:.2f}"
                for index, (name, _) in enumerate(KREA2_FUNCTIONAL_AREAS)
            )
            lines.append(
                f"{group['title']}: {'on' if setting['enabled'] else 'off'}, "
                f"master multiplier {setting['scale']:.3f}; {scales}; "
                f"applied {len(applied[group['id']])} LoRA(s)"
            )
        result = (patched_model, "\n".join(lines), next_stack)
        return {
            "ui": {
                "krea2_functional_post_execution": [
                    json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
                ]
            },
            "result": result,
        }


class Krea2LoraFunctionalMatrixTestControllerV1(Krea2LoraLayerMatrixPostAdjusterV2):
    DESCRIPTION = (
        "Reads a six-zone matrix weight record and generates baseline, "
        "current-matrix, single-LoRA, and single-LoRA/single-zone isolation "
        "model sequences; also outputs per-cell labels and structured matrix "
        "snapshots for batch sampling and XYZ Grid."
    )
    RETURN_TYPES = ("MODEL", "STRING", "STRING", "INT", "INT", "INT")
    RETURN_NAMES = (
        "models",
        "case_labels",
        "matrix_snapshots",
        "case_count",
        "columns",
        "cells_per_grid",
    )
    OUTPUT_IS_LIST = (True, True, True, False, False, False)
    FUNCTION = "build_cases"
    CATEGORY = "Yeban/Krea2/LoRA Testing"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_weight_record": ("LORA_STACK",),
                "test_plan": (["full", "quick", "areas_only"],),
                "include_disabled_loras": ("BOOLEAN", {"default": False}),
                "isolation_weight": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05},
                ),
                "disable_txtfusion_for_area": ("BOOLEAN", {"default": True}),
                "max_cases": (
                    "INT",
                    {"default": 64, "min": 1, "max": 256, "step": 1},
                ),
                "area_weight_source": (
                    [
                        "controller_total_weights",
                        "current_matrix",
                        "fixed_isolation_weight",
                    ],
                ),
                "test_matrix_config": (
                    "STRING",
                    {
                        "default": '{"version":2,"default_weights":[1,1,1,1,1,1],"loras":[]}',
                        "multiline": False,
                    },
                ),
            }
        }

    @staticmethod
    def _current_test_strength(item):
        for field in ("post_strength", "normalized_strength", "strength"):
            if field in item:
                try:
                    return float(item.get(field) or 0.0)
                except (TypeError, ValueError):
                    return 0.0
        return 0.0

    @classmethod
    def _isolation_test_strength(cls, item):
        current = cls._current_test_strength(item)
        if current != 0.0:
            return current
        for field in ("input_strength", "normalized_strength", "strength"):
            try:
                value = float(item.get(field) or 0.0)
            except (TypeError, ValueError):
                value = 0.0
            if value != 0.0:
                return value
        return 0.0

    @staticmethod
    def _lora_label(item):
        name = str(item.get("lora") or "")
        filename = name.replace("\\", "/").rsplit("/", 1)[-1]
        return filename.rsplit(".", 1)[0] if filename else str(item.get("id") or "LoRA")

    @classmethod
    def _area_matrix_weight(cls, item, area_index):
        layer_weights = item.get("layer_weights")
        if not isinstance(layer_weights, (list, tuple)):
            layer_weights = cls._expand_functional_weights(
                item.get("functional_weights")
            )
        segment_indexes = KREA2_FUNCTIONAL_AREAS[area_index][1]
        values = []
        for segment_index in segment_indexes:
            try:
                values.append(float(layer_weights[segment_index]))
            except (IndexError, TypeError, ValueError):
                values.append(0.0)
        return sum(values) / len(values) if values else 0.0

    @classmethod
    def _short_lora_label(cls, item, max_length=16):
        label = cls._lora_label(item)
        for suffix in ("_krea2_loraholic", "-krea2-loraholic", "_loraholic"):
            if label.lower().endswith(suffix):
                label = label[: -len(suffix)]
                break
        return label if len(label) <= max_length else f"{label[:max_length - 1]}…"

    @classmethod
    def _controller_test_config(cls, value):
        try:
            payload = json.loads(value) if isinstance(value, str) else copy.deepcopy(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = {}
        payload = payload if isinstance(payload, dict) else {}
        default_weights = cls._controller_total_weights(payload.get("default_weights"))
        rows = payload.get("loras") if isinstance(payload.get("loras"), list) else []
        by_id, by_name = {}, {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            weights = cls._controller_total_weights(row.get("total_weights"))
            if bool(row.get("uniform_enabled", False)):
                try:
                    uniform_total = float(row.get("uniform_total_weight", 1.0))
                except (TypeError, ValueError):
                    uniform_total = 1.0
                uniform_total = max(0.0, min(100.0, uniform_total))
                weights = [uniform_total] * len(KREA2_FUNCTIONAL_AREAS)
            group_id = str(row.get("group_id") or "")
            lora_id = str(row.get("lora_id") or "")
            lora_name = str(row.get("lora") or "")
            if group_id and lora_id:
                by_id[(group_id, lora_id)] = weights
            if lora_name:
                by_name[lora_name] = weights
        return default_weights, by_id, by_name

    @staticmethod
    def _controller_total_weights(value):
        raw = value if isinstance(value, (list, tuple)) else []
        weights = []
        for index in range(len(KREA2_FUNCTIONAL_AREAS)):
            try:
                weight = float(raw[index]) if index < len(raw) else 1.0
            except (TypeError, ValueError):
                weight = 1.0
            weights.append(max(0.0, min(100.0, weight)))
        return weights

    @classmethod
    def _expand_controller_total_weights(cls, value):
        functional_weights = cls._controller_total_weights(value)
        layer_weights = [0.0] * len(KREA2_LAYER_RANGES)
        for functional_index, (_, segment_indexes) in enumerate(KREA2_FUNCTIONAL_AREAS):
            for segment_index in segment_indexes:
                layer_weights[segment_index] = functional_weights[functional_index]
        return layer_weights

    @classmethod
    def _controller_weights_for_item(cls, group, item, config):
        default_weights, by_id, by_name = config
        return list(
            by_id.get(
                (str(group.get("id") or ""), str(item.get("id") or "")),
                by_name.get(str(item.get("lora") or ""), default_weights),
            )
        )

    @classmethod
    def _prepare_controller_groups(
        cls,
        groups,
        candidates,
        config,
        selected=None,
        area_index=None,
        disable_txtfusion=False,
    ):
        prepared = copy.deepcopy(groups)
        candidate_keys = {
            (str(group.get("id") or ""), str(item.get("id") or ""))
            for group, item in candidates
        }
        selected_key = tuple(str(value or "") for value in selected) if selected else None
        for group in prepared:
            for item in group.get("loras", []):
                key = (str(group.get("id") or ""), str(item.get("id") or ""))
                enabled = key in candidate_keys and (selected_key is None or key == selected_key)
                item["on"] = enabled
                item["test_strength"] = 1.0 if enabled else 0.0
                if not enabled:
                    continue
                weights = cls._controller_weights_for_item(group, item, config)
                if area_index is not None:
                    weights = [
                        weight if index == area_index else 0.0
                        for index, weight in enumerate(weights)
                    ]
                item["functional_weights"] = list(weights)
                item["layer_weights"] = cls._expand_controller_total_weights(weights)
                if disable_txtfusion:
                    item["txtfusion_mode"] = TXTFUSION_MODE_OFF
        return prepared

    @classmethod
    def _prepare_groups(cls, groups, selected=None, area_index=None, area_weight=1.0, disable_txtfusion=False):
        prepared = copy.deepcopy(groups)
        selected_group_id = selected[0] if selected else None
        selected_lora_id = selected[1] if selected else None
        for group in prepared:
            for item in group.get("loras", []):
                is_selected = (
                    selected is None
                    or (
                        group.get("id") == selected_group_id
                        and item.get("id") == selected_lora_id
                    )
                )
                item["on"] = bool(item.get("on", True)) if selected is None else is_selected
                item["test_strength"] = (
                    cls._current_test_strength(item)
                    if selected is None
                    else cls._isolation_test_strength(item) if is_selected else 0.0
                )
                if area_index is not None and is_selected:
                    weights = [0.0] * len(KREA2_LAYER_RANGES)
                    for segment_index in KREA2_FUNCTIONAL_AREAS[area_index][1]:
                        weights[segment_index] = float(area_weight)
                    item["layer_weights"] = weights
                    item["functional_weights"] = [
                        float(area_weight) if index == area_index else 0.0
                        for index in range(len(KREA2_FUNCTIONAL_AREAS))
                    ]
                    if disable_txtfusion:
                        item["txtfusion_mode"] = TXTFUSION_MODE_OFF
        return prepared

    @classmethod
    def _case_snapshot(cls, index, case_type, label, groups, source_hash, **details):
        payload = {
            "schema_version": 1,
            "kind": "krea2_functional_matrix_test_case",
            "case_index": index,
            "case_type": case_type,
            "label": label,
            "source_config_hash": source_hash or "",
            "details": details,
            "groups": copy.deepcopy(groups),
        }
        payload["case_hash"] = cls._payload_hash(payload)
        return payload

    def build_cases(
        self,
        model,
        lora_weight_record,
        test_plan="full",
        include_disabled_loras=False,
        isolation_weight=1.0,
        disable_txtfusion_for_area=True,
        max_cases=64,
        area_weight_source="controller_total_weights",
        test_matrix_config='{"version":2,"default_weights":[1,1,1,1,1,1],"loras":[]}',
    ):
        stacks, groups, merged_base_model = self._merge_input_stacks([lora_weight_record])
        if not stacks:
            raise ValueError(
                "lora_weight_record must come from a Krea2 matrix loader or post adjuster."
            )
        plan = str(test_plan or "full").strip().lower()
        if plan not in {"full", "quick", "areas_only"}:
            plan = "full"
        isolation_weight = max(0.0, min(10.0, float(isolation_weight)))
        max_cases = max(1, min(256, int(max_cases)))
        area_weight_source = str(area_weight_source or "controller_total_weights").strip().lower()
        if area_weight_source not in {
            "controller_total_weights",
            "current_matrix",
            "fixed_isolation_weight",
        }:
            area_weight_source = "controller_total_weights"
        controller_config = self._controller_test_config(test_matrix_config)
        base_model = merged_base_model or model
        source_hash = str(lora_weight_record.get("config_hash") or "")

        candidates = []
        for group in groups:
            for item in group.get("loras", []):
                if not item.get("lora"):
                    continue
                current_strength = self._current_test_strength(item)
                current_enabled = bool(item.get("on", True) and current_strength != 0.0)
                if current_enabled or include_disabled_loras:
                    candidates.append((group, item))

        specs = []
        if plan != "areas_only":
            specs.append({"type": "baseline"})
            specs.append({"type": "current"})
            specs.append({"type": "controller_all"})
        for lora_index, (group, item) in enumerate(candidates, start=1):
            if plan in {"full", "quick"} and len(candidates) > 1:
                specs.append(
                    {
                        "type": "lora",
                        "group": group,
                        "item": item,
                        "lora_index": lora_index,
                    }
                )
            if plan in {"full", "areas_only"}:
                for area_index in range(len(KREA2_FUNCTIONAL_AREAS)):
                    specs.append(
                        {
                            "type": "area",
                            "group": group,
                            "item": item,
                            "lora_index": lora_index,
                            "area_index": area_index,
                        }
                    )
        if not specs:
            raise ValueError("No LoRA test cases were generated from the connected record.")
        if len(specs) > max_cases:
            raise ValueError(
                f"The selected plan creates {len(specs)} cases, above max_cases={max_cases}. "
                "Increase max_cases or use test_plan=quick."
            )

        models, labels, snapshots = [], [], []
        for index, spec in enumerate(specs):
            case_type = spec["type"]
            details = {}
            if case_type == "baseline":
                case_groups = copy.deepcopy(groups)
                for group in case_groups:
                    for item in group.get("loras", []):
                        item["on"] = False
                        item["test_strength"] = 0.0
                        item["txtfusion_mode"] = TXTFUSION_MODE_OFF
                label = f"{index + 1:02d} Baseline | all LoRA off"
            elif case_type == "current":
                case_groups = self._prepare_groups(groups)
                label = f"{index + 1:02d} All LoRA | current matrix"
            elif case_type == "controller_all":
                case_groups = self._prepare_controller_groups(
                    groups,
                    candidates,
                    controller_config,
                    disable_txtfusion=bool(disable_txtfusion_for_area),
                )
                label = f"{index + 1:02d} All LoRA | controller zones"
            else:
                source_group = spec["group"]
                source_item = spec["item"]
                lora_index = spec["lora_index"]
                short_lora_label = self._short_lora_label(source_item)
                selected = (source_group["id"], source_item["id"])
                top_strength = self._isolation_test_strength(source_item)
                details.update(
                    {
                        "group_id": source_group["id"],
                        "group_title": source_group["title"],
                        "lora_id": source_item["id"],
                        "lora": source_item.get("lora") or "",
                        "top_strength": top_strength,
                    }
                )
                if case_type == "lora":
                    case_groups = self._prepare_controller_groups(
                        groups,
                        candidates,
                        controller_config,
                        selected=selected,
                        disable_txtfusion=bool(disable_txtfusion_for_area),
                    )
                    label = (
                        f"{index + 1:02d} L{lora_index} {short_lora_label} | controller zones"
                    )
                else:
                    area_index = spec["area_index"]
                    area_name, segment_indexes = KREA2_FUNCTIONAL_AREAS[area_index]
                    blocks = [
                        block
                        for segment_index in segment_indexes
                        for block in KREA2_LAYER_RANGES[segment_index][1]
                    ]
                    matrix_weight = self._area_matrix_weight(source_item, area_index)
                    controller_weights = self._controller_weights_for_item(
                        source_group, source_item, controller_config
                    )
                    if area_weight_source == "controller_total_weights":
                        area_weight = controller_weights[area_index]
                        test_strength = 1.0
                        case_groups = self._prepare_controller_groups(
                            groups,
                            candidates,
                            controller_config,
                            selected=selected,
                            area_index=area_index,
                            disable_txtfusion=bool(disable_txtfusion_for_area),
                        )
                    else:
                        area_weight = (
                            matrix_weight
                            if area_weight_source == "current_matrix"
                            else isolation_weight
                        )
                        test_strength = top_strength
                        case_groups = self._prepare_groups(
                            groups,
                            selected=selected,
                            area_index=area_index,
                            area_weight=area_weight,
                            disable_txtfusion=bool(disable_txtfusion_for_area),
                        )
                    details.update(
                        {
                            "area_index": area_index,
                            "area": area_name,
                            "segments": list(segment_indexes),
                            "blocks": blocks,
                            "isolation_weight": isolation_weight,
                            "area_weight_source": area_weight_source,
                            "matrix_weight": matrix_weight,
                            "applied_area_weight": area_weight,
                            "effective_weight": test_strength * area_weight,
                            "txtfusion_mode": (
                                TXTFUSION_MODE_OFF
                                if disable_txtfusion_for_area
                                else self._txtfusion_mode(source_item.get("txtfusion_mode"))
                            ),
                        }
                    )
                    label = (
                        f"{index + 1:02d} L{lora_index} {area_name} | "
                        f"{blocks[0]}-{blocks[-1]} | total {test_strength * area_weight:.2f}"
                    )
            patched_model, _, _, _ = self._apply_matrix_loras(
                base_model, case_groups, "test_strength"
            )
            snapshot = self._case_snapshot(
                index,
                case_type,
                label,
                case_groups,
                source_hash,
                **details,
            )
            models.append(patched_model)
            labels.append(label)
            snapshots.append(
                json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
            )

        has_area_cases = any(spec["type"] == "area" for spec in specs)
        columns = 6 if has_area_cases else max(1, min(4, len(specs)))
        cells_per_grid = 6 if has_area_cases else max(1, len(specs))
        return models, labels, snapshots, len(specs), columns, cells_per_grid


class Krea2LoraLayerMatrixStackMergerV2(Krea2LayerMatrixMixin):
    DESCRIPTION = "Merges several Krea2 layered LoRA matrix weight records so one post-adjuster can control multiple chained upstream loaders."
    RETURN_TYPES = ("LORA_STACK", "STRING")
    RETURN_NAMES = ("LoRA Weight Record", "Effect Notes")
    FUNCTION = "merge_stacks"
    CATEGORY = "LoRA/Weight Management"

    @classmethod
    def INPUT_TYPES(cls):
        optional = {
            f"lora_weight_record{i}": ("LORA_STACK",)
            for i in range(2, 9)
        }
        return {
            "required": {"lora_weight_record1": ("LORA_STACK",)},
            "optional": optional,
            "hidden": {},
        }

    @staticmethod
    def _is_matrix_stack(value):
        return isinstance(value, dict) and value.get("kind") == "krea2_layer_matrix_v2"

    def merge_stacks(self, lora_weight_record1, **kwargs):
        inputs = [lora_weight_record1] + [kwargs.get(f"lora_weight_record{i}") for i in range(2, 9)]
        stacks = [value for value in inputs if self._is_matrix_stack(value)]
        if not stacks:
            return (
                {
                    "version": 1,
                    "kind": "krea2_layer_matrix_v2",
                    "krea2_dit_segment_version": KREA2_DIT_SEGMENT_VERSION,
                    "base_model": None,
                    "dynamic_groups": [],
                    "groups": [],
                    "krea2_layer_ranges": [name for name, _ in KREA2_LAYER_RANGES],
                },
                "No Krea2 layered LoRA matrix weight records to merge.",
            )

        merged_groups = []
        used_group_ids = set()
        source_count = 0
        lora_count = 0
        for stack_index, stack in enumerate(stacks, start=1):
            source_count += 1
            groups = self._matrix_groups_from_value({"groups": stack.get("groups") or stack.get("dynamic_groups")})
            for group in groups:
                if not group.get("loras"):
                    continue
                base_id = _safe_id(group.get("id"), f"group_{stack_index}")
                group_id = base_id
                suffix = 2
                while group_id in used_group_ids:
                    group_id = f"{base_id}_{suffix}"
                    suffix += 1
                used_group_ids.add(group_id)
                copied = copy.deepcopy(group)
                copied["id"] = group_id
                if group_id != base_id:
                    copied["title"] = f"{copied['title']} {stack_index}"
                for lora_index, item in enumerate(copied.get("loras", []), start=1):
                    item["id"] = _safe_id(item.get("id"), f"lora_{stack_index}_{lora_index}")
                    if "normalized_strength" not in item:
                        item["normalized_strength"] = float(item.get("strength", 0.0) or 0.0)
                    lora_count += 1
                merged_groups.append(copied)

        base_model = next((stack.get("base_model") for stack in stacks if stack.get("base_model") is not None), None)
        merged_stack = {
            "version": 1,
            "kind": "krea2_layer_matrix_v2",
            "krea2_dit_segment_version": KREA2_DIT_SEGMENT_VERSION,
            "base_model": base_model,
            "dynamic_groups": copy.deepcopy(merged_groups),
            "groups": copy.deepcopy(merged_groups),
            "krea2_layer_ranges": [name for name, _ in KREA2_LAYER_RANGES],
            "merged_from": source_count,
        }
        lines = [f"Effect: merged {source_count} Krea2 layered LoRA matrix weight record(s) into {len(merged_groups)} group(s), {lora_count} LoRA(s) total."]
        for group in merged_groups:
            lines.append(f"{group['title']}: {len(group.get('loras', []))} LoRA(s)")
        return merged_stack, "\n".join(lines)


NODE_CLASS_MAPPINGS = {
    "Krea2LoraFunctionalMatrixLoaderV2": Krea2LoraFunctionalMatrixLoaderV2,
    "Krea2LoraFunctionalMatrixPostAdjusterV3": Krea2LoraFunctionalMatrixPostAdjusterV3,
    "Krea2LoraFunctionalMatrixTestControllerV1": Krea2LoraFunctionalMatrixTestControllerV1,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2LoraFunctionalMatrixLoaderV2": "Yeban - Krea2 Six-Zone LoRA Loader V2",
    "Krea2LoraFunctionalMatrixPostAdjusterV3": "Yeban - Krea2 Six-Zone LoRA Post-Adjuster V3",
    "Krea2LoraFunctionalMatrixTestControllerV1": "Yeban - Krea2 Six-Zone Matrix Test Controller V1",
}
