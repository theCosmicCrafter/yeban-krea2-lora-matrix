# Yeban Krea2 LoRA Matrix

Krea2 专用的 ComfyUI LoRA 六区矩阵节点包，用于把多个 LoRA 按 Krea2 DiT `blocks 0–27`
分区路由，并提供后置调节、单 LoRA/单区域隔离测试和 XYZ 对比图。

## 主要功能

- **六区 LoRA 加载器 V2**：每个 LoRA 可独立分配到构图形体、主体特征、画风笔触、色彩光影、材质纹理和细节质感。
- **六区后置调节器 V3**：按分组总倍率和六区倍率继续调整。
- **测试控制器**：自动生成基线、当前矩阵、单 LoRA 和单 LoRA × 六区测试序列。
- **XYZ 对比图**：把批量测试结果排成带标签网格。
- **矩阵工具**：独/静、行列复制粘贴、清零、锁定、撤销和工作流内预设。
- **覆盖检测**：根据 safetensors 头部判断 LoRA 实际包含的 Krea2 blocks。

> 六区名称是基于实测的操作性倾向，不是 Krea2 官方发布的固定语义分层。

## 节点

- `Krea2LoraFunctionalMatrixLoaderV2`
- `Krea2LoraFunctionalMatrixPostAdjusterV3`
- `Krea2LoraFunctionalMatrixTestControllerV1`
- `Krea2LoraLayerMatrixStackMergerV2`
- `YebanLoraTestXYZGrid`
- `YebanLoraTestFullXYZGrid`

为了保持旧工作流兼容，包内仍保留 V1 和 12 段节点的内部 ID。

## 安装

### Comfy Registry / ComfyUI Manager

Registry 发布后，搜索 `Yeban Krea2 LoRA Matrix` 安装。

### Git

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/wsq194/yeban-krea2-lora-matrix.git Yeban_Krea2_Lora_Matrix
```

安装后重启 ComfyUI。请不要与旧版 `My_Custom_Nodes` 中的同 ID Krea2 节点同时安装。

## 基本接线

```text
基础 Krea2 MODEL → 六区 LoRA 加载器 V2 → 采样器
                         └→ LoRA权重记录 → 六区后置调节器 V3
                         └→ LoRA权重记录 → 测试控制器 → 批量采样 → XYZ 对比图
```

进行对照测试时，请固定提示词、参考图、latent 尺寸、采样参数和 seed，每次只改变矩阵变量。

## 兼容性

当前已验证：

- ComfyUI `0.27.0`
- ComfyUI Frontend `1.45.20`
- Python `3.12`
- Windows + NVIDIA CUDA

其他系统和 ComfyUI 版本欢迎测试反馈。

## License

[MIT](LICENSE)
