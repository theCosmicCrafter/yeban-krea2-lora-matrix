import copy
import json

import comfy.sd

from .lora_power_normalized_loader import (
    ANY_TYPE,
    FlexibleOptionalInputType,
    LoraNormalizationMixin,
    NORMALIZE_MODES,
    POST_NORMALIZE_MODES,
)


DEFAULT_GROUPS = (
    {"id": "person", "title": "人物 LoRA", "normalized": False, "target": 1.0, "mode": "不归一化"},
    {"id": "style", "title": "风格 LoRA", "normalized": True, "target": 1.0, "mode": "总权重归一化"},
    {"id": "quality", "title": "质量 LoRA", "normalized": True, "target": 1.0, "mode": "总权重归一化"},
    {"id": "nsfw", "title": "NSFW LoRA", "normalized": True, "target": 1.0, "mode": "总权重归一化"},
)


class DynamicGroupMixin(LoraNormalizationMixin):
    @staticmethod
    def _state_from_value(value):
        if not isinstance(value, str) or not value.strip():
            return None
        try:
            state = json.loads(value)
        except (TypeError, ValueError):
            return None
        return state if isinstance(state, dict) else None

    @staticmethod
    def _groups_from_value(value):
        raw_groups = value.get("groups") if isinstance(value, dict) else None
        raw_groups = raw_groups if isinstance(raw_groups, list) else DEFAULT_GROUPS
        groups, used = [], set()
        for index, raw in enumerate(raw_groups):
            if not isinstance(raw, dict):
                continue
            group_id = str(raw.get("id") or f"group_{index + 1}").strip()
            if not group_id or group_id in used:
                continue
            used.add(group_id)
            normalized = bool(raw.get("normalized", group_id != "person"))
            mode = raw.get("mode", "总权重归一化") if normalized else "不归一化"
            if mode not in NORMALIZE_MODES:
                mode = "总权重归一化"
            groups.append(
                {
                    "id": group_id,
                    "title": str(raw.get("title") or group_id).strip() or group_id,
                    "normalized": normalized,
                    "target": float(raw.get("target", 1.0) or 0.0),
                    "mode": mode,
                }
            )
        return groups or [copy.deepcopy(group) for group in DEFAULT_GROUPS]

    def _apply_dynamic_loras(self, base_model, groups, grouped, field):
        patched_model, applied = base_model, {group["id"]: [] for group in groups}
        for group in groups:
            group_id = group["id"]
            for item in grouped[group_id]:
                if not item.get("on", True) or not item.get("lora"):
                    continue
                strength = float(item.get(field, 0.0) or 0.0)
                if strength == 0.0:
                    continue
                lora, metadata = self._load_lora(item["lora"])
                patched_model, _ = comfy.sd.load_lora_for_models(
                    patched_model, None, lora, strength, 0, lora_metadata=metadata
                )
                applied[group_id].append({**item, "applied_strength": strength})
        return patched_model, applied


class LoraDynamicGroupNormalizedLoader(DynamicGroupMixin):
    DESCRIPTION = "可手动添加、改名的 LoRA 分组加载器；每组独立归一化，并输出可供动态后置调节器使用的权重记录。"
    RETURN_TYPES = ("MODEL", "STRING", "LORA_STACK")
    RETURN_NAMES = ("MODEL", "作用说明", "LoRA权重记录")
    FUNCTION = "load_loras"
    CATEGORY = "LoRA/工具"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                # A fixed, ordinary widget slot. The frontend hides it and uses it
                # as the canonical JSON state for the dynamic editor.
                "dynamic_state": ("STRING", {"default": "", "multiline": False}),
            },
            "optional": FlexibleOptionalInputType(ANY_TYPE),
            "hidden": {},
        }

    def load_loras(self, model, dynamic_state="", **kwargs):
        state = self._state_from_value(dynamic_state)
        groups = self._groups_from_value({"groups": state.get("groups")} if state else kwargs.get("dynamic_groups"))
        group_ids = {group["id"] for group in groups}
        grouped = {group["id"]: [] for group in groups}
        state_loras = state.get("loras") if state else None
        if isinstance(state_loras, list):
            candidates = ((f"dynamic_lora_{index}", value) for index, value in enumerate(state_loras))
        else:
            candidates = ((key, value) for key, value in kwargs.items() if key.startswith("dynamic_lora_"))
        for key, value in candidates:
            if not isinstance(value, dict):
                continue
            group_id, lora_name = value.get("group_id"), value.get("lora")
            if group_id in group_ids and lora_name and lora_name not in ("None", "NONE"):
                grouped[group_id].append({"key": key, "on": bool(value.get("on", True)), "lora": lora_name, "strength": float(value.get("strength", 1.0) or 0.0)})

        overall = state.get("overall", {}) if state else (kwargs.get("dynamic_overall") if isinstance(kwargs.get("dynamic_overall"), dict) else {})
        overall_enabled = bool(overall.get("enabled", False))
        overall_target = float(overall.get("target", 1.5) or 0.0)
        settings = {}
        for group in groups:
            group_id = group["id"]
            scale = 1.0 if not group["normalized"] else self._get_scale(
                self._active_values(grouped[group_id]), group["target"], group["mode"]
            )
            settings[group_id] = {"target": group["target"], "mode": group["mode"], "scale": scale}
        normalized_ids = [group["id"] for group in groups if group["normalized"]]
        overall_values = [
            float(item.get("strength", 0.0) or 0.0) * settings[group_id]["scale"]
            for group_id in normalized_ids
            for item in grouped[group_id]
            if item.get("on", True) and item.get("lora")
        ]
        total = sum(abs(value) for value in overall_values)
        overall_scale = overall_target / total if overall_enabled and total else 1.0
        for group in groups:
            group_id = group["id"]
            for item in grouped[group_id]:
                raw = float(item["strength"])
                item["normalized_strength"] = raw if not group["normalized"] else raw * settings[group_id]["scale"] * overall_scale

        patched_model, applied = self._apply_dynamic_loras(model, groups, grouped, "normalized_strength")
        stack = {
            "version": 3,
            "base_model": model,
            "dynamic_groups": copy.deepcopy(groups),
            "groups": grouped,
            "loader_settings": {"groups": settings, "overall_enabled": overall_enabled, "overall_target": overall_target, "overall_scale": overall_scale},
        }
        lines = ["作用：动态分组 LoRA 独立归一化。", f"整体归一化：{'开启' if overall_enabled else '关闭'}，目标 {overall_target:.3f}"]
        for group in groups:
            group_id = group["id"]
            before, after, _, _ = self._group_stats(grouped[group_id], "strength", "normalized_strength")
            lines.append(f"{group['title']}：{before:.3f} -> {after:.3f}，已应用 {len(applied[group_id])} 个")
        return (patched_model, "\n".join(lines), stack)


class LoraDynamicGroupPostAdjuster(DynamicGroupMixin):
    DESCRIPTION = "读取动态分组 LoRA 权重记录，自动生成同名功能区并继续缩放或归一化。"
    RETURN_TYPES = ("MODEL", "STRING", "LORA_STACK")
    RETURN_NAMES = ("MODEL", "作用说明", "LoRA权重记录")
    FUNCTION = "adjust_loras"
    CATEGORY = "LoRA/工具"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",), "LoRA权重记录": ("LORA_STACK",)},
            "optional": FlexibleOptionalInputType(ANY_TYPE),
            "hidden": {},
        }

    def adjust_loras(self, model, LoRA权重记录, **kwargs):
        if not isinstance(LoRA权重记录, dict) or not LoRA权重记录.get("dynamic_groups"):
            return (model, "请连接动态分组加载器的 LoRA权重记录 输出。", LoRA权重记录)
        groups = self._groups_from_value({"groups": LoRA权重记录.get("dynamic_groups")})
        grouped = {group["id"]: copy.deepcopy(LoRA权重记录.get("groups", {}).get(group["id"], [])) for group in groups}
        base_model = LoRA权重记录.get("base_model") or model
        source_field = "post_strength" if any("post_strength" in item for items in grouped.values() for item in items) else "normalized_strength"
        settings = {}
        for group in groups:
            group_id = group["id"]
            value = kwargs.get(f"dynamic_post_{group_id}") if isinstance(kwargs.get(f"dynamic_post_{group_id}"), dict) else {}
            enabled = bool(value.get("enabled", True))
            scale = float(value.get("scale", 1.0) or 0.0)
            mode = value.get("mode", "不归一化")
            target = float(value.get("target", 1.0) or 0.0)
            if mode not in POST_NORMALIZE_MODES:
                mode = "不归一化"
            normalize_scale = self._get_scale(self._active_values(grouped[group_id], source_field), target, mode)
            settings[group_id] = {"enabled": enabled, "scale": scale, "mode": mode, "target": target, "normalize_scale": normalize_scale}
            for item in grouped[group_id]:
                source = float(item.get(source_field, item.get("normalized_strength", 0.0)) or 0.0)
                item["input_strength"] = source
                item["post_strength"] = source * scale * normalize_scale if enabled else 0.0
        overall = kwargs.get("dynamic_post_overall") if isinstance(kwargs.get("dynamic_post_overall"), dict) else {}
        overall_enabled = bool(overall.get("enabled", False))
        overall_scale = float(overall.get("scale", 1.0) or 0.0) if overall_enabled else 1.0
        for items in grouped.values():
            for item in items:
                item["post_strength"] *= overall_scale
        patched_model, applied = self._apply_dynamic_loras(base_model, groups, grouped, "post_strength")
        next_stack = {key: copy.deepcopy(value) for key, value in LoRA权重记录.items() if key not in ("base_model", "groups")}
        next_stack.update({"base_model": base_model, "groups": grouped, "post_settings": {"groups": settings, "overall_enabled": overall_enabled, "overall_scale": overall_scale}})
        lines = ["作用：按动态分组继续调节 LoRA 权重。"]
        for group in groups:
            group_id = group["id"]
            before, after, _, _ = self._group_stats(grouped[group_id], "input_strength", "post_strength")
            lines.append(f"{group['title']}：{before:.3f} -> {after:.3f}，已应用 {len(applied[group_id])} 个")
        return (patched_model, "\n".join(lines), next_stack)


NODE_CLASS_MAPPINGS = {
    "LoraDynamicGroupNormalizedLoader": LoraDynamicGroupNormalizedLoader,
    "LoraDynamicGroupPostAdjuster": LoraDynamicGroupPostAdjuster,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoraDynamicGroupNormalizedLoader": "LoRA 动态分组归一化加载器",
    "LoraDynamicGroupPostAdjuster": "LoRA 动态分组后置调节器",
}
