"""
评估脚本：评估OCR模型性能
计算字符准确率和编辑距离
"""
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

# 尝试导入 editdistance，如果失败则使用纯Python实现
try:
    import editdistance
    HAS_EDITDISTANCE = True
except ImportError:
    HAS_EDITDISTANCE = False
    print("警告: editdistance 包未安装，使用纯Python实现（速度较慢）")


def python_edit_distance(s1, s2):
    """
    纯Python实现的编辑距离（Levenshtein距离）
    用于在 editdistance 包不可用时使用
    
    参数:
        s1: 字符串1
        s2: 字符串2
    返回:
        编辑距离
    """
    if len(s1) < len(s2):
        return python_edit_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            # 插入、删除、替换的成本
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]


def edit_distance(s1, s2):
    """
    计算编辑距离的统一接口
    优先使用 editdistance 包，否则使用纯Python实现
    """
    if HAS_EDITDISTANCE:
        return editdistance.eval(s1, s2)
    else:
        return python_edit_distance(s1, s2)


def calculate_accuracy(predictions, targets, dataset):
    """
    计算字符级准确率
    
    参数:
        predictions: 预测序列 [batch, seq_len]
        targets: 目标序列 [batch, seq_len]
        dataset: 数据集对象（用于解码）
    返回:
        准确率（0-1之间）
    """
    correct_chars = 0
    total_chars = 0
    
    for pred, tgt in zip(predictions, targets):
        # 解码
        pred_text = dataset.decode_text(pred.cpu().tolist())
        tgt_text = dataset.decode_text(tgt.cpu().tolist())
        
        # 统计正确字符数
        for p, t in zip(pred_text, tgt_text):
            if p == t:
                correct_chars += 1
            total_chars += 1
        
        # 如果长度不同，剩余部分都是错误的
        total_chars += abs(len(pred_text) - len(tgt_text))
    
    return correct_chars / total_chars if total_chars > 0 else 0.0


def calculate_edit_distance(predictions, targets, dataset):
    """
    计算平均编辑距离
    
    参数:
        predictions: 预测序列 [batch, seq_len]
        targets: 目标序列 [batch, seq_len]
        dataset: 数据集对象（用于解码）
    返回:
        平均编辑距离
    """
    total_distance = 0
    count = 0
    
    for pred, tgt in zip(predictions, targets):
        # 解码
        pred_text = dataset.decode_text(pred.cpu().tolist())
        tgt_text = dataset.decode_text(tgt.cpu().tolist())
        
        # 计算编辑距离
        distance = edit_distance(pred_text, tgt_text)
        total_distance += distance
        count += 1
    
    return total_distance / count if count > 0 else 0.0


def calculate_sequence_accuracy(predictions, targets, dataset):
    """
    计算序列级准确率（整个句子必须完全正确）
    
    参数:
        predictions: 预测序列 [batch, seq_len]
        targets: 目标序列 [batch, seq_len]
        dataset: 数据集对象（用于解码）
    返回:
        准确率（0-1之间）
    """
    correct_sequences = 0
    total_sequences = 0
    
    for pred, tgt in zip(predictions, targets):
        pred_text = dataset.decode_text(pred.cpu().tolist())
        tgt_text = dataset.decode_text(tgt.cpu().tolist())
        
        if pred_text == tgt_text:
            correct_sequences += 1
        total_sequences += 1
    
    return correct_sequences / total_sequences if total_sequences > 0 else 0.0


def evaluate_model(model, dataloader, device, dataset, 
                  use_forgetting=False, forgetting_decay=None):
    """
    评估模型性能
    
    参数:
        model: OCR模型
        dataloader: 数据加载器
        device: 设备
        dataset: 数据集对象
        use_forgetting: 是否使用遗忘机制
        forgetting_decay: 遗忘衰减函数
    返回:
        评估指标字典
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_texts = []
    max_pred_len = 0
    
    with torch.no_grad():
        for images, targets, texts in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            targets = targets.to(device)
            
            # 准备记忆衰减权重
            memory_attention_weights = None
            if use_forgetting and forgetting_decay is not None:
                seq_len = 32
                positions = torch.arange(seq_len, dtype=torch.float32, device=device)
                memory_attention_weights = forgetting_decay(positions, seq_len)
            
            # 贪婪解码生成预测
            predictions = model.greedy_decode(
                images, 
                max_len=targets.size(1),
                sos_token=dataset.SOS_TOKEN,
                eos_token=dataset.EOS_TOKEN,
                memory_attention_weights=memory_attention_weights,
                device=device
            )
            
            all_predictions.append(predictions)
            all_targets.append(targets)
            all_texts.extend(texts)
            max_pred_len = max(max_pred_len, predictions.size(1))
    
    # 填充所有预测到相同长度
    padded_predictions = []
    for pred in all_predictions:
        if pred.size(1) < max_pred_len:
            # 用PAD token (0) 填充
            padding = torch.zeros(pred.size(0), max_pred_len - pred.size(1), 
                                 dtype=pred.dtype, device=pred.device)
            pred = torch.cat([pred, padding], dim=1)
        padded_predictions.append(pred)
    
    # 合并所有批次
    all_predictions = torch.cat(padded_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # 计算指标
    char_accuracy = calculate_accuracy(all_predictions, all_targets, dataset)
    seq_accuracy = calculate_sequence_accuracy(all_predictions, all_targets, dataset)
    avg_edit_distance = calculate_edit_distance(all_predictions, all_targets, dataset)
    
    # 打印一些示例
    print("\n=== 示例预测 ===")
    for i in range(min(5, len(all_predictions))):
        pred_text = dataset.decode_text(all_predictions[i].cpu().tolist())
        tgt_text = all_texts[i]
        edit_dist = edit_distance(pred_text, tgt_text)
        print(f"目标: {tgt_text:15s} | 预测: {pred_text:15s} | 编辑距离: {edit_dist}")
    
    return {
        'char_accuracy': char_accuracy,
        'seq_accuracy': seq_accuracy,
        'avg_edit_distance': avg_edit_distance,
        'predictions': all_predictions,
        'targets': all_targets,
        'texts': all_texts
    }


def evaluate_forgetting_impact(model, device, dataset_class, 
                               forgetting_strengths=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                               num_samples=200, batch_size=32):
    """
    评估不同遗忘强度对模型性能的影响
    
    参数:
        model: 训练好的OCR模型
        device: 设备
        dataset_class: 数据集类
        forgetting_strengths: 要测试的遗忘强度列表
        num_samples: 每个强度的样本数
        batch_size: 批次大小
    返回:
        结果字典
    """
    from train import create_forgetting_decay
    
    results = {
        'forgetting_strengths': [],
        'char_accuracies': [],
        'seq_accuracies': [],
        'avg_edit_distances': []
    }
    
    print("\n=== 评估遗忘强度影响 ===")
    
    for strength in forgetting_strengths:
        print(f"\n测试遗忘强度: {strength:.2f}")
        
        # 创建数据集（图像模糊）
        test_dataset = dataset_class(
            num_samples=num_samples,
            apply_forgetting=True,
            forgetting_strength=strength
        )
        
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        # 创建注意力衰减函数
        forgetting_decay = create_forgetting_decay(decay_strength=strength)
        
        # 评估
        metrics = evaluate_model(
            model, test_loader, device, test_dataset,
            use_forgetting=True,
            forgetting_decay=forgetting_decay
        )
        
        # 记录结果
        results['forgetting_strengths'].append(strength)
        results['char_accuracies'].append(metrics['char_accuracy'])
        results['seq_accuracies'].append(metrics['seq_accuracy'])
        results['avg_edit_distances'].append(metrics['avg_edit_distance'])
        
        print(f"字符准确率: {metrics['char_accuracy']:.4f}")
        print(f"序列准确率: {metrics['seq_accuracy']:.4f}")
        print(f"平均编辑距离: {metrics['avg_edit_distance']:.4f}")
    
    return results


def plot_forgetting_analysis(results, save_path='forgetting_analysis.png'):
    """
    绘制遗忘强度分析图
    
    参数:
        results: evaluate_forgetting_impact的返回结果
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    strengths = results['forgetting_strengths']
    
    # 字符准确率
    axes[0].plot(strengths, results['char_accuracies'], 'o-', linewidth=2, markersize=8)
    axes[0].set_xlabel('遗忘强度', fontsize=12)
    axes[0].set_ylabel('字符准确率', fontsize=12)
    axes[0].set_title('字符准确率 vs 遗忘强度', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])
    
    # 序列准确率
    axes[1].plot(strengths, results['seq_accuracies'], 'o-', linewidth=2, 
                markersize=8, color='orange')
    axes[1].set_xlabel('遗忘强度', fontsize=12)
    axes[1].set_ylabel('序列准确率', fontsize=12)
    axes[1].set_title('序列准确率 vs 遗忘强度', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])
    
    # 编辑距离
    axes[2].plot(strengths, results['avg_edit_distances'], 'o-', linewidth=2, 
                markersize=8, color='red')
    axes[2].set_xlabel('遗忘强度', fontsize=12)
    axes[2].set_ylabel('平均编辑距离', fontsize=12)
    axes[2].set_title('编辑距离 vs 遗忘强度', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n分析图已保存到 {save_path}")


def plot_compression_analysis(baseline_results, compressed_results, 
                              compression_ratios, save_path='compression_analysis.png'):
    """
    绘制压缩率分析图（对比baseline和压缩后的性能）
    
    参数:
        baseline_results: baseline的评估结果
        compressed_results: 不同压缩率的评估结果列表
        compression_ratios: 压缩率列表
        save_path: 保存路径
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 提取数据
    char_accs = [r['char_accuracy'] for r in compressed_results]
    edit_dists = [r['avg_edit_distance'] for r in compressed_results]
    
    # 添加baseline点
    compression_ratios_with_baseline = [1.0] + compression_ratios
    char_accs_with_baseline = [baseline_results['char_accuracy']] + char_accs
    edit_dists_with_baseline = [baseline_results['avg_edit_distance']] + edit_dists
    
    # 绘制双y轴图
    ax1 = ax
    ax2 = ax.twinx()
    
    line1 = ax1.plot(compression_ratios_with_baseline, char_accs_with_baseline, 
                    'o-', linewidth=2, markersize=8, color='blue', label='字符准确率')
    ax1.set_xlabel('压缩率 (相对原始)', fontsize=12)
    ax1.set_ylabel('字符准确率', fontsize=12, color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.set_ylim([0, 1.05])
    ax1.grid(True, alpha=0.3)
    
    line2 = ax2.plot(compression_ratios_with_baseline, edit_dists_with_baseline, 
                    's-', linewidth=2, markersize=8, color='red', label='编辑距离')
    ax2.set_ylabel('平均编辑距离', fontsize=12, color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    
    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='best')
    
    plt.title('信息压缩性能分析', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"压缩分析图已保存到 {save_path}")


if __name__ == "__main__":
    # 测试评估流程
    from data_generator import TextImageDataset, create_dataloaders
    from model import OCRModel
    import torch
    
    print("测试评估流程...")
    
    # 创建数据
    _, val_loader, vocab_size = create_dataloaders(
        train_size=50, val_size=30, batch_size=8
    )
    
    # 创建模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = OCRModel(vocab_size=vocab_size, d_model=128, nhead=4, num_layers=2)
    model = model.to(device)
    model.eval()
    
    # 获取数据集对象
    test_dataset = TextImageDataset(num_samples=30)
    
    # 评估
    metrics = evaluate_model(model, val_loader, device, test_dataset)
    
    print("\n=== 评估结果 ===")
    print(f"字符准确率: {metrics['char_accuracy']:.4f}")
    print(f"序列准确率: {metrics['seq_accuracy']:.4f}")
    print(f"平均编辑距离: {metrics['avg_edit_distance']:.4f}")
    
    print("\n评估测试完成！")

