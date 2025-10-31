### 1. 简单复现分析DeepSeek-OCR (2025)
### Idea Summary

你的项目核心是一个轻量版的 **“光学压缩 + 类人遗忘机制” OCR 模型实验**，灵感来自论文 *DeepSeek-OCR (2025)*。
目标是验证：

> 用图像（视觉 token）代替文本（语言 token）是否能有效压缩信息；并模拟人类记忆的“遗忘”过程，让旧信息逐步模糊或降权。

---

### How to Do It (针对你的 4070 Laptop)

1. **构建简化模型**

   * 使用一个轻量 CNN 编码器提取图像特征（例如卷积三层）；
   * 使用一个小型 Transformer 解码器生成文字。
   * 数据可用合成文本图像（用 `PIL` 绘制随机句子）。

2. **设置两种实验条件**

   * **Baseline**：无遗忘机制，输入图像清晰。
   * **Forgetting**：旧样本图像进行高斯模糊或下采样，或在 Transformer 注意力中乘以衰减权重。

3. **比较结果**

   * 记录字符级准确率和编辑距离（Edit Distance）；
   * 分析模糊强度与准确率的关系，绘制性能曲线。
   * 结论：适度退化仍能保持性能，高退化导致信息损失。

---

### 200-word English Project Proposal

**Title:** Optical Context Compression and Human-like Forgetting in OCR Models

This project explores a lightweight implementation of *optical context compression* inspired by the DeepSeek-OCR paper. The goal is to investigate whether visual representations can efficiently compress text information while incorporating a human-like forgetting mechanism. We will develop a small CNN–Transformer OCR model that converts text images into character sequences. Two experimental setups will be compared: (1) a baseline model trained on clean images, and (2) a “forgetting” model where older images are progressively blurred or downsampled to simulate memory decay. The experiments will measure character accuracy and edit distance across different degradation levels, visualizing how recognition quality changes with compression strength. The implementation will be optimized for a single NVIDIA RTX 4070 Laptop GPU (8 GB), using synthetic datasets and mixed-precision training for efficiency. This study aims to reproduce key trends reported in DeepSeek-OCR—high precision under 10× compression and gradual performance decay beyond that—and to analyze the feasibility of optical compression as a computational analogy to human memory decay.


### 2.做一个图像识别的
