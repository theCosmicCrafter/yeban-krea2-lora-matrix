"""Standalone registration entry for the Yeban Krea2 LoRA Matrix node pack."""

from .krea2_lora_layer_matrix_v2 import (
    NODE_CLASS_MAPPINGS as MATRIX_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as MATRIX_NODE_DISPLAY_NAME_MAPPINGS,
)
from .krea2_lora_test_matrix import (
    NODE_CLASS_MAPPINGS as TEST_NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as TEST_NODE_DISPLAY_NAME_MAPPINGS,
)

# Import the local HTTP routes after the node modules so the UI can query LoRA
# block coverage, structural delta energy, and cache state. ComfyUI initializes
# PromptServer before loading custom-node packages.
from . import krea2_lora_cache_api as _krea2_lora_cache_api  # noqa: F401,E402


NODE_CLASS_MAPPINGS = {
    **MATRIX_NODE_CLASS_MAPPINGS,
    **TEST_NODE_CLASS_MAPPINGS,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    **MATRIX_NODE_DISPLAY_NAME_MAPPINGS,
    **TEST_NODE_DISPLAY_NAME_MAPPINGS,
}

CONTROL_NODES = {
    "Krea2LoraLayerMatrixLoaderV2",
    "Krea2LoraFunctionalMatrixLoaderV1",
    "Krea2LoraFunctionalMatrixLoaderV2",
    "Krea2LoraLayerMatrixPostAdjusterV2",
    "Krea2LoraFunctionalMatrixPostAdjusterV3",
    "Krea2LoraLayerMatrixStackMergerV2",
}
TEST_NODES = {
    "Krea2LoraFunctionalMatrixTestControllerV1",
    "YebanKrea2LoraTestMatrix",
    "YebanLoraTestXYZGrid",
    "YebanLoraTestFullXYZGrid",
}

for node_id in CONTROL_NODES:
    if node_id in NODE_CLASS_MAPPINGS:
        NODE_CLASS_MAPPINGS[node_id].CATEGORY = "🌙 夜半工作室/Krea2/LoRA控制"
for node_id in TEST_NODES:
    if node_id in NODE_CLASS_MAPPINGS:
        NODE_CLASS_MAPPINGS[node_id].CATEGORY = "🌙 夜半工作室/Krea2/LoRA测试"

WEB_DIRECTORY = "./web/js"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
]
