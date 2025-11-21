# Stage 1 实验指南：拐点与模式分析

## 实验目标

找出OCR模型在不同模糊模式下的性能拐点，即性能急剧下降的临界模糊强度。

---

## 实验设计

### 训练阶段
- **训练数据**: 只使用**清晰图像** (blur = 0.0)
- **样本数量**: 2000训练 + 400验证
- **模型架构**: CNN-Transformer
- **训练轮数**: 40 epochs
- **学习率**: 0.0003

### 测试阶段
测试 **4种模糊模式** × **16种模糊强度** = **64个测试条件**

#### 4种模糊模式:
1. **Uniform (均匀模糊)**: `████████`
   - 整张图片应用相同强度的模糊
   
2. **Progressive (渐进模糊)**: `███▓▒░░░`
   - 从左到右：模糊 → 清晰
   - 模拟"旧记忆模糊，新记忆清晰"
   
3. **Reverse Progressive (反向渐进)**: `░░░▒▓███`
   - 从左到右：清晰 → 模糊
   - 模拟"新记忆清晰，旧记忆模糊"
   
4. **Random (随机分段)**: `█░█▒░█▒░`
   - 随机分段应用不同强度的模糊

#### 16种模糊强度:
From 0.0 to 3.0 with 0.2 step:
0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0

- 0.0: Clear (no blur)
- 0.2-0.8: Light blur
- 1.0-1.8: Medium blur  
- 2.0-2.8: Heavy blur
- 3.0: Extreme blur

---

## 快速开始

### 方法1: 一键运行完整实验

```bash
# 使用GPU
python run_stage1_experiment.py --device cuda

# 使用CPU
python run_stage1_experiment.py --device cpu

# 自定义参数
python run_stage1_experiment.py \
    --device cuda \
    --train_size 2000 \
    --val_size 400 \
    --num_epochs 40 \
    --num_test_samples 500
```

### 方法2: 分步运行

#### 步骤1: 训练模型（只用清晰图像）

```bash
python train_on_clear_only.py \
    --train_size 2000 \
    --val_size 400 \
    --num_epochs 40 \
    --device cuda
```

输出示例:
```
训练完成!
模型保存在: results/clear_only_20251120_123456
```

#### 步骤2: 全面测试（4模式 × 7强度）

```bash
python test_clear_model_comprehensive.py \
    --model_path results/clear_only_20251120_123456/best_model.pth \
    --num_samples 500 \
    --device cuda
```

---

## 输出文件

实验完成后，会在 `results/clear_only_YYYYMMDD_HHMMSS/` 目录下生成：

1. **best_model.pth** - 训练好的模型
2. **config.json** - 训练配置
3. **training_history.json** - 训练历史（loss曲线）
4. **comprehensive_test_results.json** - 全面测试结果（JSON格式）
5. **comprehensive_test_results.png** - 可视化图表

---

## 结果解读

### 1. 拐点识别

在 `comprehensive_test_results.json` 中查看每种模式的准确率曲线：

```json
{
  "uniform": {
    "Clear": {"char_accuracy": 0.79},
    "Light": {"char_accuracy": 0.74},
    "Medium": {"char_accuracy": 0.72},
    "Heavy": {"char_accuracy": 0.70},   // ← 拐点附近
    "Very Heavy": {"char_accuracy": 0.64},  // ← 急剧下降
    "Extreme": {"char_accuracy": 0.59}
  }
}
```

**拐点判断标准**：
- 准确率下降幅度突然变大（例如 >5%）
- 通常在 blur = 2.0-2.5 之间

### 2. 模式对比

比较4种模式在相同模糊强度下的表现：

- **最鲁棒的模式**: 在高模糊强度下仍保持较高准确率
- **最脆弱的模式**: 在低模糊强度下就急剧下降

### 3. 可视化图表

`comprehensive_test_results.png` 包含两个图：

**左图 - 准确率曲线**:
- X轴: 模糊强度 (0.0-3.0)
- Y轴: 字符准确率 (0-100%)
- 4条曲线代表4种模式
- 可以清晰看出拐点位置

**右图 - 热力图**:
- 行: 4种模糊模式
- 列: 7种模糊强度
- 颜色: 准确率（绿色=高，红色=低）

---

## 实验假设与预期结果

### 假设
1. **训练只用清晰图像**，模型会学习字符的清晰特征
2. 测试时遇到模糊，性能会逐渐下降
3. 存在一个**临界点**，超过后性能急剧恶化

### 预期结果
1. **拐点存在**: 在 blur = 2.0-2.5 附近
2. **模式差异**: 不同模糊模式的鲁棒性可能不同
3. **性能退化**: 清晰 (79%) → 极端模糊 (60%)

---

## 后续分析

完成Stage 1后，可以进行：

### Stage 2: 跨模式泛化测试
- 对比"混合策略训练"vs"单一策略训练"
- 测试模型是否学到了抽象字符特征

### Stage 3: 改进策略
- 混合模糊强度训练
- 数据增强
- 架构改进

---

## 故障排除

### 问题1: CUDA out of memory

解决方案:
```bash
# 减小batch size
# 修改 train_on_clear_only.py 中的 batch_size=32 → 16

# 或使用CPU
python run_stage1_experiment.py --device cpu
```

### 问题2: 训练不收敛

检查:
- 验证损失是否在下降？
- 是否触发了早停？(patience=20)
- 学习率是否合适？(默认0.0003)

### 问题3: 测试速度慢

优化:
```bash
# 减少测试样本数
python test_clear_model_comprehensive.py \
    --model_path xxx \
    --num_samples 200  # 从500降到200
```

---

## 时间估计

- **训练**: 约20-40分钟 (GPU) / 2-4小时 (CPU)
- **测试**: 约10-20分钟 (GPU) / 30-60分钟 (CPU)
- **总计**: 约30-60分钟 (GPU) / 2.5-5小时 (CPU)

---

## 参考

- 模糊实现: `ComprehensiveBlurTestDataset` in `test_clear_model_comprehensive.py`
- 训练逻辑: `train_on_clear_only.py`
- 评估指标: `evaluate.py`

