import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import comfy.sd
import comfy.utils
import folder_paths


_LORA_CACHE = {}


def _load_label_font(label_height):
    size = max(14, min(28, int(label_height) - 16))
    candidates = [
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "msyh.ttc"),
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "simhei.ttf"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _load_lora_state(lora_name):
    path = folder_paths.get_full_path("loras", lora_name)
    if not path:
        raise FileNotFoundError(f"LoRA not found: {lora_name}")
    cached = _LORA_CACHE.get(path)
    if cached is None:
        cached = comfy.utils.load_torch_file(path, safe_load=True)
        _LORA_CACHE.clear()
        _LORA_CACHE[path] = cached
    return cached


class YebanKrea2LoraTestMatrix:
    @classmethod
    def INPUT_TYPES(cls):
        lora_files = folder_paths.get_filename_list("loras")
        folders = sorted({os.path.dirname(name) for name in lora_files if os.path.dirname(name)})
        return {
            "required": {
                "model": ("MODEL",),
                "lora_folder": (folders or [""],),
                "prompt": ("STRING", {"multiline": True}),
                "strengths": ("STRING", {"default": "0.6, 0.8, 1.0, 1.2", "multiline": False}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING", "STRING", "INT")
    RETURN_NAMES = ("models", "prompts", "cell_labels", "strength_count")
    OUTPUT_IS_LIST = (True, True, True, False)
    FUNCTION = "expand"
    CATEGORY = "夜半/Krea2/LoRA测试"

    def expand(self, model, lora_folder, prompt, strengths):
        try:
            strength_values = [float(value.strip()) for value in str(strengths).replace(";", ",").split(",") if value.strip()]
        except ValueError as error:
            raise ValueError("Strengths must be comma-separated numbers, for example: 0.6, 0.8, 1.0") from error
        if not strength_values:
            raise ValueError("At least one LoRA strength is required")
        if len(strength_values) > 16:
            raise ValueError("A maximum of 16 LoRA strengths can be tested at once")
        models, prompt_list, labels = [], [], []
        prefix = str(lora_folder).rstrip("\\/") + os.sep
        lora_names = sorted(
            name for name in folder_paths.get_filename_list("loras")
            if name.startswith(prefix) and name.lower().endswith(".safetensors")
        )
        if not lora_names:
            raise ValueError(f"No LoRA files found in folder: {lora_folder}")
        for lora_name in lora_names:
            lora = _load_lora_state(lora_name)
            stem = os.path.splitext(os.path.basename(lora_name))[0]
            for strength in strength_values:
                patched_model, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0.0)
                models.append(patched_model)
                prompt_list.append(prompt)
                labels.append(f"{stem} | strength {strength:.2f}")
        return models, prompt_list, labels, len(strength_values)


class YebanLoraTestXYZGrid:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "cell_labels": ("STRING", {"forceInput": True}),
                "columns": ("INT", {"forceInput": True, "min": 1, "max": 16}),
                "cells_per_grid": ("INT", {"forceInput": True, "min": 1, "max": 16}),
                "label_height": ("INT", {"default": 44, "min": 1, "max": 120}),
                "layout_mode": ([
                    "自动：单权重网格，多权重分列",
                    "按权重分列",
                    "自动网格",
                    "固定列数",
                ],),
                "fixed_columns": ("INT", {"default": 4, "min": 1, "max": 16}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("xyz_grid",)
    INPUT_IS_LIST = True
    FUNCTION = "compose"
    CATEGORY = "夜半/Krea2/LoRA测试"

    def compose(
        self,
        images,
        cell_labels,
        columns,
        cells_per_grid,
        label_height,
        layout_mode="自动：单权重网格，多权重分列",
        fixed_columns=4,
    ):
        columns = int(columns[0] if isinstance(columns, list) else columns)
        cells_per_grid = int(cells_per_grid[0] if isinstance(cells_per_grid, list) else cells_per_grid)
        label_height = int(label_height[0] if isinstance(label_height, list) else label_height)
        layout_mode = layout_mode[0] if isinstance(layout_mode, list) else layout_mode
        fixed_columns = int(fixed_columns[0] if isinstance(fixed_columns, list) else fixed_columns)
        tensors = []
        for item in images:
            if isinstance(item, torch.Tensor):
                tensors.extend([frame for frame in item])
        labels = [str(x) for x in cell_labels]
        if not tensors:
            raise ValueError("No images received for XYZ grid")
        width = max(int(t.shape[1]) for t in tensors)
        height = max(int(t.shape[0]) for t in tensors)
        font = _load_label_font(label_height)
        if layout_mode == "固定列数":
            columns = fixed_columns
        elif layout_mode == "自动网格" or (
            layout_mode == "自动：单权重网格，多权重分列" and cells_per_grid <= 1
        ):
            columns = max(1, min(16, int(np.ceil(np.sqrt(len(tensors))))))
        else:
            columns = max(1, columns)
        rows = (len(tensors) + columns - 1) // columns
        canvas = Image.new("RGB", (columns * width, rows * (height + label_height)), "#151515")
        draw = ImageDraw.Draw(canvas)
        for index, tensor in enumerate(tensors):
            array = (tensor.detach().cpu().clamp(0, 1).numpy() * 255).astype("uint8")
            image = Image.fromarray(array, "RGB")
            x = (index % columns) * width
            y = (index // columns) * (height + label_height)
            canvas.paste(image, (x, y))
            label = labels[index] if index < len(labels) else f"cell {index + 1}"
            draw.text((x + 8, y + height + 8), label, fill="white", font=font)
        grid = torch.from_numpy(np.array(canvas).astype("float32") / 255.0)
        return (grid.unsqueeze(0),)


class YebanLoraTestFullXYZGrid:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "cell_labels": ("STRING", {"forceInput": True}),
                "columns": ("INT", {"forceInput": True, "min": 1, "max": 16}),
                "label_height": ("INT", {"default": 44, "min": 1, "max": 120}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("xyz_grid",)
    INPUT_IS_LIST = True
    FUNCTION = "compose"
    CATEGORY = "夜半/Krea2/LoRA测试"

    def compose(self, images, cell_labels, columns, label_height):
        columns = int(columns[0] if isinstance(columns, list) else columns)
        label_height = int(label_height[0] if isinstance(label_height, list) else label_height)
        tensors = []
        for item in images:
            if isinstance(item, torch.Tensor):
                tensors.extend([frame for frame in item])
        labels = [str(x) for x in cell_labels]
        if not tensors:
            raise ValueError("No images received for full XYZ grid")

        width = max(int(t.shape[1]) for t in tensors)
        height = max(int(t.shape[0]) for t in tensors)
        rows = (len(tensors) + columns - 1) // columns
        font = _load_label_font(label_height)
        canvas = Image.new("RGB", (columns * width, rows * (height + label_height)), "#151515")
        draw = ImageDraw.Draw(canvas)
        for index, tensor in enumerate(tensors):
            array = (tensor.detach().cpu().clamp(0, 1).numpy() * 255).astype("uint8")
            image = Image.fromarray(array, "RGB")
            x = (index % columns) * width
            y = (index // columns) * (height + label_height)
            canvas.paste(image, (x, y))
            label = labels[index] if index < len(labels) else f"cell {index + 1}"
            draw.text((x + 8, y + height + 8), label, fill="white", font=font)

        grid = torch.from_numpy(np.array(canvas).astype("float32") / 255.0)
        return (grid.unsqueeze(0),)


NODE_CLASS_MAPPINGS = {
    "YebanKrea2LoraTestMatrix": YebanKrea2LoraTestMatrix,
    "YebanLoraTestXYZGrid": YebanLoraTestXYZGrid,
    "YebanLoraTestFullXYZGrid": YebanLoraTestFullXYZGrid,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "YebanKrea2LoraTestMatrix": "夜半-Krea2 LoRA 测试矩阵",
    "YebanLoraTestXYZGrid": "夜半-LoRA XYZ 对比图",
    "YebanLoraTestFullXYZGrid": "夜半-LoRA 完整 XYZ 总表",
}
