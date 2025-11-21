"""
渐进式信息退化数据集
模拟记忆随时间逐渐淡化的过程
"""
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFilter, ImageDraw, ImageFont
import numpy as np
import random
import string


class ProgressiveDegradationDataset(Dataset):
    """
    渐进式退化数据集
    支持多个退化等级，模拟从清晰到模糊的连续变化
    """
    
    # 定义退化等级（模拟时间维度）
    DEGRADATION_LEVELS = {
        'level_0': {'name': 'Fresh (t=0)',     'blur': 0.0,  'description': '刚看到，完全清晰'},
        'level_1': {'name': 'Recent (t=1h)',   'blur': 0.2,  'description': '1小时前，轻微模糊'},
        'level_2': {'name': 'Hours (t=6h)',    'blur': 0.4,  'description': '6小时前，中度模糊'},
        'level_3': {'name': 'Days (t=1d)',     'blur': 0.6,  'description': '1天前，较大模糊'},
        'level_4': {'name': 'Weeks (t=1w)',    'blur': 0.8,  'description': '1周前，重度模糊'},
        'level_5': {'name': 'Months (t=1m)',   'blur': 1.0,  'description': '1月前，极度模糊'},
    }
    
    def __init__(self, num_samples=1000, img_height=32, img_width=128,
                 max_length=10, vocabulary=None,
                 degradation_strategy='mixed',
                 specific_level=None,
                 split='train'):
        """
        参数:
            num_samples: 样本数量
            img_height: 图像高度
            img_width: 图像宽度
            max_length: 最大文本长度
            vocabulary: 字符词汇表
            degradation_strategy: 退化策略
                - 'mixed': 混合所有等级（训练用）
                - 'uniform': 均匀退化（对照实验）
                - 'progressive': 渐进退化（开头模糊，末尾清晰 - 旧记忆模糊）
                - 'reverse_progressive': 反向渐进（开头清晰，末尾模糊 - 新记忆模糊）
                - 'random': 随机退化（噪声）
                - 'specific': 特定等级（测试用）
            specific_level: 当strategy='specific'时，指定等级名称
            split: 数据分割 ('train', 'val', 'test')，用于防止数据泄露
        """
        self.num_samples = num_samples
        self.img_height = img_height
        self.img_width = img_width
        self.max_length = max_length
        self.degradation_strategy = degradation_strategy
        self.specific_level = specific_level
        self.split = split
        
        # 词汇表
        if vocabulary is None:
            self.vocabulary = string.digits + string.ascii_lowercase
        else:
            self.vocabulary = vocabulary
        
        # 字符映射
        self.char_to_idx = {char: idx + 3 for idx, char in enumerate(self.vocabulary)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.PAD_TOKEN = 0
        self.SOS_TOKEN = 1
        self.EOS_TOKEN = 2
        self.vocab_size = len(self.vocabulary) + 3
        
        # 预生成文本
        self.samples = self._generate_samples()
    
    # 全局共享的文本池（所有数据集使用相同文本）
    _SHARED_TEXT_POOL = None
    _TEXT_POOL_SIZE = 3000  # 足够大的文本池
    
    @classmethod
    def _get_shared_text_pool(cls):
        """获取或创建共享的文本池"""
        if cls._SHARED_TEXT_POOL is None:
            # 固定随机种子，确保每次运行生成相同的文本池
            random_state = random.getstate()
            random.seed(42)
            
            cls._SHARED_TEXT_POOL = []
            for _ in range(cls._TEXT_POOL_SIZE):
                length = random.randint(3, 10)
                text = ''.join(random.choices(string.digits + string.ascii_lowercase, k=length))
                cls._SHARED_TEXT_POOL.append(text)
            
            # 恢复随机状态
            random.setstate(random_state)
        
        return cls._SHARED_TEXT_POOL
    
    def _generate_samples(self):
        """从共享文本池中采样，根据split确保训练/验证/测试不重叠"""
        text_pool = self._get_shared_text_pool()
        
        # 根据split选择文本池的不同部分（防止数据泄露）
        if self.split == 'train':
            # 训练集：使用前60%的文本池（索引0-1799）
            pool_subset = text_pool[:1800]
        elif self.split == 'val':
            # 验证集：使用中间20%的文本池（索引1800-2399）
            pool_subset = text_pool[1800:2400]
        elif self.split == 'test':
            # 测试集：使用后20%的文本池（索引2400-2999）
            pool_subset = text_pool[2400:]
        else:
            # 默认使用全部文本池（用于示例生成等）
            pool_subset = text_pool
        
        # 从子池中随机采样（允许在子池内重复）
        samples = random.choices(pool_subset, k=self.num_samples)
        
        return samples
    
    def _apply_progressive_blur(self, img, text_length, max_blur_strength=1.0):
        """
        应用渐进式模糊：开头模糊（旧记忆），末尾清晰（新记忆）
        
        参数:
            img: PIL Image
            text_length: 文本长度
            max_blur_strength: 最大模糊强度（0.0-1.0），用于控制整体退化程度
        """
        img_array = np.array(img).astype(np.float32)
        h, w, c = img_array.shape
        
        # 为每个水平位置计算模糊强度
        # 左边（开头）→ 高模糊（旧记忆）
        # 右边（末尾）→ 低模糊（新记忆）
        result = np.zeros_like(img_array)
        
        # 分段处理，每段应用不同的模糊
        num_segments = 10
        segment_width = w // num_segments
        
        for i in range(num_segments):
            x_start = i * segment_width
            x_end = (i + 1) * segment_width if i < num_segments - 1 else w
            
            # 计算该段的模糊强度（从左到右递减）
            position_ratio = i / num_segments  # 0 → 1
            blur_strength = (1.0 - position_ratio) * max_blur_strength  # 根据最大强度缩放
            blur_radius = blur_strength * 3.0  # 最大3像素
            
            # 提取该段
            segment = img_array[:, x_start:x_end, :]
            segment_img = Image.fromarray(segment.astype(np.uint8))
            
            # 应用模糊
            if blur_radius > 0.1:
                segment_img = segment_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            
            # 放回
            result[:, x_start:x_end, :] = np.array(segment_img)
        
        return Image.fromarray(result.astype(np.uint8))
    
    def _apply_reverse_progressive_blur(self, img, text_length, max_blur_strength=1.0):
        """
        应用反向渐进式模糊：开头清晰（新记忆），末尾模糊（旧记忆）
        
        参数:
            img: PIL Image
            text_length: 文本长度
            max_blur_strength: 最大模糊强度（0.0-1.0），用于控制整体退化程度
        """
        img_array = np.array(img).astype(np.float32)
        h, w, c = img_array.shape
        
        # 为每个水平位置计算模糊强度
        # 左边（开头）→ 低模糊（新记忆清晰）
        # 右边（末尾）→ 高模糊（旧记忆模糊）
        result = np.zeros_like(img_array)
        
        # 分段处理，每段应用不同的模糊
        num_segments = 10
        segment_width = w // num_segments
        
        for i in range(num_segments):
            x_start = i * segment_width
            x_end = (i + 1) * segment_width if i < num_segments - 1 else w
            
            # 计算该段的模糊强度（从左到右递增）
            position_ratio = i / num_segments  # 0 → 1
            blur_strength = position_ratio * max_blur_strength  # 根据最大强度缩放
            blur_radius = blur_strength * 3.0  # 最大3像素
            
            # 提取该段
            segment = img_array[:, x_start:x_end, :]
            segment_img = Image.fromarray(segment.astype(np.uint8))
            
            # 应用模糊
            if blur_radius > 0.1:
                segment_img = segment_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            
            # 放回
            result[:, x_start:x_end, :] = np.array(segment_img)
        
        return Image.fromarray(result.astype(np.uint8))
    
    def _apply_random_blur(self, img, max_blur_strength=1.0):
        """
        应用随机模糊：每个区域随机决定是否模糊
        
        参数:
            img: PIL Image
            max_blur_strength: 最大模糊强度（0.0-1.0），用于控制整体退化程度
        """
        img_array = np.array(img).astype(np.float32)
        h, w, c = img_array.shape
        result = np.zeros_like(img_array)
        
        num_segments = 8
        segment_width = w // num_segments
        
        for i in range(num_segments):
            x_start = i * segment_width
            x_end = (i + 1) * segment_width if i < num_segments - 1 else w
            
            # 随机决定模糊强度（根据最大强度缩放）
            blur_radius = random.choice([0.0, 0.5, 1.0, 2.0, 3.0]) * max_blur_strength
            
            segment = img_array[:, x_start:x_end, :]
            segment_img = Image.fromarray(segment.astype(np.uint8))
            
            if blur_radius > 0.1:
                segment_img = segment_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            
            result[:, x_start:x_end, :] = np.array(segment_img)
        
        return Image.fromarray(result.astype(np.uint8))
    
    def _text_to_image(self, text):
        """生成文本图像"""
        img = Image.new('RGB', (self.img_width, self.img_height), color='white')
        draw = ImageDraw.Draw(img)
        
        try:
            font = ImageFont.truetype("arial.ttf", size=20)
        except:
            font = ImageFont.load_default()
        
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        x = (self.img_width - text_width) // 2
        y = (self.img_height - text_height) // 2
        
        draw.text((x, y), text, fill='black', font=font)
        
        return img
    
    def _apply_degradation(self, img, text):
        """
        根据策略应用退化
        
        参数:
            img: PIL Image
            text: 文本字符串
        返回:
            退化后的图像
        """
        if self.degradation_strategy == 'mixed':
            # 随机选择一个退化等级
            level_key = random.choice(list(self.DEGRADATION_LEVELS.keys()))
            blur_strength = self.DEGRADATION_LEVELS[level_key]['blur']
            blur_radius = blur_strength * 3.0
            if blur_radius > 0:
                img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        elif self.degradation_strategy == 'uniform':
            # 均匀模糊（随机选择等级，保证多样性）
            level_key = random.choice(list(self.DEGRADATION_LEVELS.keys()))
            blur_strength = self.DEGRADATION_LEVELS[level_key]['blur']
            blur_radius = blur_strength * 3.0
            if blur_radius > 0:
                img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        elif self.degradation_strategy == 'progressive':
            # 渐进式：开头模糊（旧），末尾清晰（新）
            # 随机选择最大模糊强度，保证多样性
            level_key = random.choice(list(self.DEGRADATION_LEVELS.keys()))
            max_blur_strength = self.DEGRADATION_LEVELS[level_key]['blur']
            img = self._apply_progressive_blur(img, len(text), max_blur_strength)
        
        elif self.degradation_strategy == 'reverse_progressive':
            # 反向渐进式：开头清晰（新），末尾模糊（旧）
            # 随机选择最大模糊强度，保证多样性
            level_key = random.choice(list(self.DEGRADATION_LEVELS.keys()))
            max_blur_strength = self.DEGRADATION_LEVELS[level_key]['blur']
            img = self._apply_reverse_progressive_blur(img, len(text), max_blur_strength)
        
        elif self.degradation_strategy == 'random':
            # 随机模糊，随机选择最大模糊强度
            level_key = random.choice(list(self.DEGRADATION_LEVELS.keys()))
            max_blur_strength = self.DEGRADATION_LEVELS[level_key]['blur']
            img = self._apply_random_blur(img, max_blur_strength)
        
        elif self.degradation_strategy == 'specific':
            # 特定等级
            if self.specific_level in self.DEGRADATION_LEVELS:
                blur_strength = self.DEGRADATION_LEVELS[self.specific_level]['blur']
                blur_radius = blur_strength * 3.0
                if blur_radius > 0:
                    img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        return img
    
    def _encode_text(self, text):
        """编码文本为索引序列"""
        indices = [self.SOS_TOKEN]
        for char in text:
            indices.append(self.char_to_idx[char])
        indices.append(self.EOS_TOKEN)
        
        while len(indices) < self.max_length + 2:
            indices.append(self.PAD_TOKEN)
        
        return indices
    
    def decode_text(self, indices):
        """解码索引序列为文本"""
        chars = []
        for idx in indices:
            if idx == self.EOS_TOKEN:
                break
            if idx == self.PAD_TOKEN or idx == self.SOS_TOKEN:
                continue
            if idx in self.idx_to_char:
                chars.append(self.idx_to_char[idx])
        return ''.join(chars)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        """
        返回:
            image: 图像tensor [C, H, W]
            target: 目标文本索引 [max_length + 2]
            text: 原始文本字符串
        """
        text = self.samples[idx]
        
        # 生成清晰图像
        img = self._text_to_image(text)
        
        # 应用退化
        img = self._apply_degradation(img, text)
        
        # 转换为tensor
        img_array = np.array(img).transpose(2, 0, 1)
        img_tensor = torch.from_numpy(img_array).float() / 255.0
        
        # 编码文本
        target = torch.tensor(self._encode_text(text), dtype=torch.long)
        
        return img_tensor, target, text


def create_progressive_dataloaders(train_size=800, val_size=200, batch_size=32,
                                   train_strategy='mixed', val_strategy='mixed'):
    """
    创建渐进退化的数据加载器
    
    参数:
        train_size: 训练集大小
        val_size: 验证集大小
        batch_size: 批次大小
        train_strategy: 训练集退化策略
        val_strategy: 验证集退化策略
    """
    train_dataset = ProgressiveDegradationDataset(
        num_samples=train_size,
        degradation_strategy=train_strategy,
        split='train'  # 确保使用训练集文本
    )
    
    val_dataset = ProgressiveDegradationDataset(
        num_samples=val_size,
        degradation_strategy=val_strategy,
        split='val'  # 确保使用验证集文本
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader, train_dataset.vocab_size


if __name__ == "__main__":
    # 测试渐进退化数据生成
    from torchvision.utils import save_image
    
    print("测试渐进式退化数据生成...")
    
    # 测试所有策略
    strategies = ['uniform', 'progressive', 'reverse_progressive', 'random']
    
    for strategy in strategies:
        print(f"\n测试策略: {strategy}")
        dataset = ProgressiveDegradationDataset(
            num_samples=10,
            degradation_strategy=strategy
        )
        
        img, target, text = dataset[0]
        print(f"  文本: '{text}'")
        print(f"  图像形状: {img.shape}")
        
        # 保存示例图像
        save_image(img, f"example_{strategy}.png")
        print(f"  已保存: example_{strategy}.png")
    
    # 测试特定等级
    print("\n测试特定退化等级:")
    for level_key, level_info in ProgressiveDegradationDataset.DEGRADATION_LEVELS.items():
        dataset = ProgressiveDegradationDataset(
            num_samples=5,
            degradation_strategy='specific',
            specific_level=level_key
        )
        
        img, target, text = dataset[0]
        save_image(img, f"example_{level_key}.png")
        print(f"  {level_info['name']}: blur={level_info['blur']:.1f}, 已保存: example_{level_key}.png")
    
    print("\n✓ 测试完成！请查看生成的图像")

