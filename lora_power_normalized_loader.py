import copy
import math

import comfy.sd
import comfy.utils
import folder_paths


class AnyType(str):
    def __ne__(self, other):
        return False


class FlexibleOptionalInputType(dict):
    def __init__(self, input_type, data=None):
        super().__init__()
        self.input_type = input_type
        self.data = data or {}
        self.update(self.data)

    def __getitem__(self, key):
        if key in self.data:
            return self.data[key]
        return (self.input_type,)

    def __contains__(self, key):
        return True


ANY_TYPE = AnyType("*")
NORMALIZE_MODES = ("Total weight normalization", "RMS energy normalization")
POST_NORMALIZE_MODES = ("No normalization", "Total weight normalization", "RMS energy normalization")
GROUPS = (
    ("person", "Character LoRA", "person_lora_"),
    ("style", "Style LoRA", "style_lora_"),
    ("quality", "Quality LoRA", "quality_lora_"),
    ("nsfw", "NSFW LoRA", "nsfw_lora_"),
)


class LoraNormalizationMixin:
    def __init__(self):
        self.loaded_loras = {}

    @staticmethod
    def _active_values(items, field="strength"):
        return [
            float(item.get(field, 0.0) or 0.0)
            for item in items
            if item.get("on", True) and item.get("lora") and float(item.get(field, 0.0) or 0.0) != 0.0
        ]

    @staticmethod
    def _get_scale(active_values, target_value, mode):
        if not active_values or mode == "No normalization":
            return 1.0
        target_value = float(target_value)
        if mode == "RMS energy normalization":
            rms = math.sqrt(sum(value * value for value in active_values) / len(active_values))
            return 1.0 if rms == 0.0 else target_value / rms

        total = sum(abs(value) for value in active_values)
        return 1.0 if total == 0.0 else target_value / total

    @classmethod
    def _overall_scale(cls, grouped, group_settings, enabled, target_value, field="strength"):
        if not enabled:
            return 1.0
        values = []
        for group_key in ("style", "quality", "nsfw"):
            group_scale = group_settings[group_key]["scale"]
            values.extend(
                float(item.get(field, 0.0) or 0.0) * group_scale
                for item in grouped[group_key]
                if item.get("on", True) and item.get("lora")
            )
        total = sum(abs(value) for value in values)
        return 1.0 if total == 0.0 else float(target_value) / total

    def _load_lora(self, lora_name):
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        cached = self.loaded_loras.get(lora_path)
        if cached is not None:
            return cached

        lora, lora_metadata = comfy.utils.load_torch_file(
            lora_path,
            safe_load=True,
            return_metadata=True,
        )
        self.loaded_loras[lora_path] = (lora, lora_metadata)
        return lora, lora_metadata

    def _apply_loras(self, base_model, grouped, field="strength"):
        patched_model = base_model
        applied = {group_key: [] for group_key, _, _ in GROUPS}
        for group_key, _, _ in GROUPS:
            for item in grouped[group_key]:
                if not item.get("on", True) or not item.get("lora"):
                    continue
                strength = float(item.get(field, 0.0) or 0.0)
                if strength == 0.0:
                    continue

                lora, lora_metadata = self._load_lora(item["lora"])
                patched_model, _ = comfy.sd.load_lora_for_models(
                    patched_model,
                    None,
                    lora,
                    strength,
                    0,
                    lora_metadata=lora_metadata,
                )
                applied[group_key].append({**item, "applied_strength": strength})
        return patched_model, applied

    @staticmethod
    def _sort_lora_key(key):
        text = str(key)
        digits = "".join(ch for ch in text.rsplit("_", 1)[-1] if ch.isdigit())
        try:
            return int(digits)
        except Exception:
            return 999999

    @staticmethod
    def _group_template():
        return {group_key: [] for group_key, _, _ in GROUPS}

    @classmethod
    def _grouped_copy(cls, grouped):
        copied = cls._group_template()
        for group_key in copied:
            copied[group_key] = [copy.deepcopy(item) for item in grouped.get(group_key, [])]
        return copied

    @staticmethod
    def _group_stats(items, field_before, field_after):
        before_values = [
            float(item.get(field_before, 0.0) or 0.0)
            for item in items
            if item.get("on", True) and item.get("lora")
        ]
        after_values = [
            float(item.get(field_after, 0.0) or 0.0)
            for item in items
            if item.get("on", True) and item.get("lora")
        ]
        before_sum = sum(abs(value) for value in before_values)
        after_sum = sum(abs(value) for value in after_values)
        before_rms = math.sqrt(sum(value * value for value in before_values) / len(before_values)) if before_values else 0.0
        after_rms = math.sqrt(sum(value * value for value in after_values) / len(after_values)) if after_values else 0.0
        return before_sum, after_sum, before_rms, after_rms


class LoraPowerNormalizedLoader(LoraNormalizationMixin):
    DESCRIPTION = (
        "Four-group LoRA loader: the Character group is never normalized; "
        "Style, Quality, and NSFW groups normalize independently; "
        "optional overall normalization applies only to Style+Quality+NSFW. "
        "This node only patches MODEL, not CLIP."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
            },
            "optional": FlexibleOptionalInputType(ANY_TYPE),
            "hidden": {},
        }

    RETURN_TYPES = ("MODEL", "STRING", "LORA_STACK")
    RETURN_NAMES = ("MODEL", "Effect Notes", "LoRA Weight Record")
    FUNCTION = "load_loras"
    CATEGORY = "LoRA/Tools"

    @staticmethod
    def _loader_group_setting(kwargs, key, title, default_target=1.0):
        value = kwargs.get(f"{key}_settings")
        if not isinstance(value, dict):
            value = {}
        target = float(value.get("target", kwargs.get(f"{title} Normalize Target", default_target)) or 0.0)
        mode = value.get("mode", kwargs.get(f"{title} Normalize Mode", "Total weight normalization"))
        if mode not in NORMALIZE_MODES:
            mode = "Total weight normalization"
        return target, mode

    def load_loras(self, model, **kwargs):
        grouped = self._collect_grouped_loras(kwargs)
        style_target, style_mode = self._loader_group_setting(kwargs, "style", "Style")
        quality_target, quality_mode = self._loader_group_setting(kwargs, "quality", "Quality")
        nsfw_target, nsfw_mode = self._loader_group_setting(kwargs, "nsfw", "NSFW")
        overall_settings = kwargs.get("overall_settings")
        if not isinstance(overall_settings, dict):
            overall_settings = {}
        overall_enabled = bool(overall_settings.get("enabled", kwargs.get("Overall Normalize", False)))
        overall_target = float(overall_settings.get("target", kwargs.get("Overall Normalize Target", 1.5)) or 0.0)
        group_settings = {
            "person": {"target": None, "mode": "No normalization", "scale": 1.0},
            "style": {
                "target": style_target,
                "mode": style_mode,
                "scale": self._get_scale(self._active_values(grouped["style"]), style_target, style_mode),
            },
            "quality": {
                "target": quality_target,
                "mode": quality_mode,
                "scale": self._get_scale(self._active_values(grouped["quality"]), quality_target, quality_mode),
            },
            "nsfw": {
                "target": nsfw_target,
                "mode": nsfw_mode,
                "scale": self._get_scale(self._active_values(grouped["nsfw"]), nsfw_target, nsfw_mode),
            },
        }
        overall_scale = self._overall_scale(grouped, group_settings, overall_enabled, overall_target)

        normalized = self._grouped_copy(grouped)
        for group_key, _, _ in GROUPS:
            for item in normalized[group_key]:
                raw = float(item["strength"])
                if group_key == "person":
                    item["normalized_strength"] = raw
                else:
                    item["normalized_strength"] = raw * group_settings[group_key]["scale"] * overall_scale

        patched_model, applied = self._apply_loras(model, normalized, "normalized_strength")
        lora_stack = {
            "version": 1,
            "base_model": model,
            "groups": normalized,
            "loader_settings": {
                "group_settings": group_settings,
                "overall_enabled": overall_enabled,
                "overall_target": overall_target,
                "overall_scale": overall_scale,
            },
        }
        report = self._build_report(normalized, applied, group_settings, overall_enabled, overall_target, overall_scale)
        return (patched_model, report, lora_stack)

    @classmethod
    def _collect_grouped_loras(cls, kwargs):
        grouped = cls._group_template()
        prefixes = [(group_key, prefix) for group_key, _, prefix in GROUPS] + [("style", "lora_")]

        for key in sorted(kwargs.keys(), key=cls._sort_lora_key):
            value = kwargs[key]
            if not isinstance(value, dict):
                continue
            matched_group = None
            for group_key, prefix in prefixes:
                if key.lower().startswith(prefix):
                    matched_group = group_key
                    break
            if matched_group is None:
                continue
            lora_name = value.get("lora")
            if not lora_name or lora_name in ("None", "NONE"):
                continue
            grouped[matched_group].append(
                {
                    "key": key,
                    "on": bool(value.get("on", True)),
                    "lora": lora_name,
                    "strength": float(value.get("strength", 1.0) or 0.0),
                    "normalized_strength": 0.0,
                }
            )
        return grouped

    @classmethod
    def _build_report(cls, grouped, applied, settings, overall_enabled, overall_target, overall_scale):
        lines = [
            "Effect:",
            "Character LoRAs are not normalized and apply at their raw strength.",
            "Style, Quality, and NSFW groups normalize independently without diluting each other.",
            "Overall normalization is optional and applies only to Style+Quality+NSFW, not Character.",
            "This node outputs a LoRA Weight Record that can feed a post-adjuster for per-area scaling.",
            "",
            "Rules:",
            "Total weight normalization: sum(abs(actual weights)) = normalize target.",
            "RMS energy normalization: sqrt(mean(actual weights^2)) = normalize target.",
            "",
            "Overall normalization:",
            f"Enabled: {overall_enabled}",
            f"Target: {overall_target:.4f}",
            f"Overall scale multiplier: {overall_scale:.6f}",
        ]

        for group_key, title, _ in GROUPS:
            lines.extend(["", f"{title}:"])
            setting = settings[group_key]
            if group_key == "person":
                lines.append("Normalize mode: No normalization")
            else:
                lines.append(f"Normalize mode: {setting['mode']}")
                lines.append(f"Normalize target: {setting['target']:.4f}")
                lines.append(f"Group scale multiplier: {setting['scale']:.6f}")
            cls._append_group_stats(lines, grouped[group_key], applied[group_key], "strength", "normalized_strength")
        return "\n".join(lines)

    @staticmethod
    def _append_group_stats(lines, items, applied, before_field, after_field):
        before_sum, after_sum, before_rms, after_rms = LoraNormalizationMixin._group_stats(items, before_field, after_field)
        active_count = sum(1 for item in items if item.get("on", True) and item.get("lora"))
        lines.extend(
            [
                f"Selected LoRAs: {len(items)}",
                f"Applied LoRAs: {len(applied)}",
                f"Absolute weight sum: {before_sum:.4f} -> {after_sum:.4f}",
                f"RMS energy: {before_rms:.4f} -> {after_rms:.4f}",
                "Details:",
            ]
        )
        applied_by_key = {item["key"]: item for item in applied}
        for index, item in enumerate(items, start=1):
            state = "on" if item.get("on", True) else "off"
            normalized = applied_by_key.get(item["key"], {}).get(after_field, item.get(after_field, 0.0))
            if not item.get("on", True):
                normalized = 0.0
            lines.append(f"{index:02d}. {state}  {item['strength']:+.4f} -> {float(normalized):+.4f}  {item['lora']}")
        if active_count == 0:
            lines.append("No enabled LoRA.")


class LoraFunctionalAreaAdjuster(LoraNormalizationMixin):
    DESCRIPTION = (
        "Takes the LoRA Weight Record from the group normalized loader and "
        "keeps normalizing and scaling the Character, Style, Quality, and "
        "NSFW functional areas. "
        "Rebuilds LoRA weights from the original base_model in the record "
        "instead of stacking on an already patched model."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_weight_record": ("LORA_STACK",),
            },
            "optional": FlexibleOptionalInputType(ANY_TYPE),
            "hidden": {},
        }

    RETURN_TYPES = ("MODEL", "STRING", "LORA_STACK")
    RETURN_NAMES = ("MODEL", "Effect Notes", "LoRA Weight Record")
    FUNCTION = "adjust_loras"
    CATEGORY = "LoRA/Tools"

    @staticmethod
    def _area_setting(kwargs, key, title, default_enabled=True):
        value = kwargs.get(f"{key}_settings")
        if not isinstance(value, dict):
            value = kwargs.get(f"{title} Settings")
        if not isinstance(value, dict):
            value = {}

        enabled = value.get("enabled", kwargs.get(f"{title} Enabled", default_enabled))
        multiplier = value.get("scale", value.get("multiplier", kwargs.get(f"{title} Scale Multiplier", 1.0)))
        mode = value.get("mode", kwargs.get(f"{title} Normalize Mode", "No normalization"))
        target = value.get("target", kwargs.get(f"{title} Normalize Target", 1.0))
        if mode not in POST_NORMALIZE_MODES:
            mode = "No normalization"
        return {
            "enabled": bool(enabled),
            "multiplier": float(multiplier),
            "mode": mode,
            "target": float(target),
        }

    def adjust_loras(self, model, lora_weight_record, **kwargs):
        if not isinstance(lora_weight_record, dict) or "groups" not in lora_weight_record:
            return (model, "No valid LoRA Weight Record received. Connect the LoRA Weight Record output of the previous loader.", lora_weight_record)

        base_model = lora_weight_record.get("base_model") or model
        grouped = self._grouped_copy(lora_weight_record.get("groups", {}))
        settings = {}
        source_field = (
            "post_strength"
            if any("post_strength" in item for group_items in grouped.values() for item in group_items)
            else "normalized_strength"
        )

        for group_key, title, _ in GROUPS:
            area = self._area_setting(kwargs, group_key, title)
            enabled = area["enabled"]
            multiplier = area["multiplier"]
            mode = area["mode"]
            target = area["target"]
            base_values = self._active_values(grouped[group_key], source_field)
            normalize_scale = self._get_scale(base_values, target, mode)
            settings[group_key] = {
                "enabled": enabled,
                "multiplier": multiplier,
                "mode": mode,
                "target": target,
                "normalize_scale": normalize_scale,
            }
            for item in grouped[group_key]:
                source = float(item.get(source_field, item.get("normalized_strength", item.get("strength", 0.0))) or 0.0)
                item["input_strength"] = source
                item["post_strength"] = source * normalize_scale * multiplier if enabled else 0.0

        overall = self._area_setting(kwargs, "overall", "Overall")
        overall_enabled = overall["enabled"]
        overall_multiplier = overall["multiplier"]
        overall_mode = overall["mode"]
        overall_target = overall["target"]
        overall_values = [
            item["post_strength"]
            for group_key, _, _ in GROUPS
            for item in grouped[group_key]
            if item.get("on", True) and item.get("lora") and item["post_strength"] != 0.0
        ]
        overall_normalize_scale = self._get_scale(overall_values, overall_target, overall_mode)
        overall_scale = (overall_normalize_scale * overall_multiplier) if overall_enabled else 1.0

        for group_key, _, _ in GROUPS:
            for item in grouped[group_key]:
                item["post_strength"] = float(item.get("post_strength", 0.0) or 0.0) * overall_scale

        patched_model, applied = self._apply_loras(base_model, grouped, "post_strength")
        next_stack = {
            key: copy.deepcopy(value)
            for key, value in lora_weight_record.items()
            if key not in ("base_model", "groups")
        }
        next_stack["base_model"] = base_model
        next_stack["groups"] = grouped
        next_stack["post_settings"] = {
            "groups": settings,
            "overall_enabled": overall_enabled,
            "overall_multiplier": overall_multiplier,
            "overall_mode": overall_mode,
            "overall_target": overall_target,
            "overall_normalize_scale": overall_normalize_scale,
            "overall_scale": overall_scale,
            "source_field": source_field,
        }
        report = self._build_report(grouped, applied, settings, next_stack["post_settings"])
        return (patched_model, report, next_stack)

    @classmethod
    def _build_report(cls, grouped, applied, settings, overall_settings):
        lines = [
            "Effect:",
            "Keeps adjusting LoRA weights per functional area; can be chained.",
            "Rebuilds weights from the original base_model in the LoRA Weight Record instead of restacking the previous node's LoRAs.",
            "",
            "Overall adjustment:",
            f"Enabled: {overall_settings['overall_enabled']}",
            f"Scale multiplier: {overall_settings['overall_multiplier']:.4f}",
            f"Normalize mode: {overall_settings['overall_mode']}",
            f"Normalize target: {overall_settings['overall_target']:.4f}",
            f"Overall final multiplier: {overall_settings['overall_scale']:.6f}",
        ]

        for group_key, title, _ in GROUPS:
            setting = settings[group_key]
            lines.extend(
                [
                    "",
                    f"{title}:",
                    f"Enabled: {setting['enabled']}",
                    f"Scale multiplier: {setting['multiplier']:.4f}",
                    f"Normalize mode: {setting['mode']}",
                    f"Normalize target: {setting['target']:.4f}",
                    f"Group normalize multiplier: {setting['normalize_scale']:.6f}",
                ]
            )
            before_sum, after_sum, before_rms, after_rms = cls._group_stats(grouped[group_key], "input_strength", "post_strength")
            lines.extend(
                [
                    f"Absolute weight sum: {before_sum:.4f} -> {after_sum:.4f}",
                    f"RMS energy: {before_rms:.4f} -> {after_rms:.4f}",
                    "Details:",
                ]
            )
            applied_by_key = {item["key"]: item for item in applied[group_key]}
            for index, item in enumerate(grouped[group_key], start=1):
                state = "on" if item.get("on", True) and setting["enabled"] else "off"
                before = float(item.get("input_strength", item.get("normalized_strength", 0.0)) or 0.0)
                after = float(applied_by_key.get(item["key"], {}).get("post_strength", item.get("post_strength", 0.0)) or 0.0)
                lines.append(f"{index:02d}. {state}  {before:+.4f} -> {after:+.4f}  {item['lora']}")
        return "\n".join(lines)


NODE_CLASS_MAPPINGS = {
    "LoraPowerNormalizedLoader": LoraPowerNormalizedLoader,
    "LoraGroupNormalizedLoaderStandalone": LoraPowerNormalizedLoader,
    "LoraFunctionalAreaAdjuster": LoraFunctionalAreaAdjuster,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoraPowerNormalizedLoader": "LoRA Group Normalized Power Loader",
    "LoraGroupNormalizedLoaderStandalone": "LoRA Group Normalized Loader Standalone",
    "LoraFunctionalAreaAdjuster": "LoRA Functional Area Post-Adjuster",
}

__version__ = "0.4.0"
