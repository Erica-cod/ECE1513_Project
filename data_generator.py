"""
数据生成器：生成合成文本图像数据
用于训练和测试OCR模型
"""
import random
import string
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import torch
from torch.utils.data import Dataset
import numpy as np


class TextImageDataset(Dataset):
    """
    生成合成文本图像的数据集
    """
    def __init__(self, num_samples=1000, img_height=32, img_width=128, 
                 max_length=10, vocabulary=None, apply_forgetting=False,
                 forgetting_strength=0.0):
        """
        参数:
            num_samples: 样本数量
            img_height: 图像高度
            img_width: 图像宽度
            max_length: 最大文本长度
            vocabulary: 字符词汇表
            apply_forgetting: 是否应用遗忘机制
            forgetting_strength: 遗忘强度 (0.0-1.0)，越大越模糊
        """
        self.num_samples = num_samples
        self.img_height = img_height
        self.img_width = img_width
        self.max_length = max_length
        self.apply_forgetting = apply_forgetting
        self.forgetting_strength = forgetting_strength
        
        # 如果没有提供词汇表，使用数字和小写字母
        if vocabulary is None:
            self.vocabulary = string.digits + string.ascii_lowercase
        else:
            self.vocabulary = vocabulary
        
        # 创建字符到索引的映射
        # 保留特殊token: 0=PAD, 1=SOS, 2=EOS
        self.char_to_idx = {char: idx + 3 for idx, char in enumerate(self.vocabulary)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.PAD_TOKEN = 0
        self.SOS_TOKEN = 1
        self.EOS_TOKEN = 2
        self.vocab_size = len(self.vocabulary) + 3
        
        # 预生成所有样本（用于一致性）
        self.samples = self._generate_samples()
    
    def _generate_samples(self):
        """预生成所有文本样本"""
        samples = []
        for _ in range(self.num_samples):
            length = random.randint(3, self.max_length)
            text = ''.join(random.choices(self.vocabulary, k=length))
            samples.append(text)
        return samples
    
    def _text_to_image(self, text, apply_blur=False, blur_radius=0.0):
        """将文本转换为图像"""
        # 创建白色背景
        img = Image.new('RGB', (self.img_width, self.img_height), color='white')
        draw = ImageDraw.Draw(img)
        
        # 尝试使用系统字体，如果失败则使用默认字体
        try:
            font = ImageFont.truetype("arial.ttf", size=20)
        except:
            font = ImageFont.load_default()
        
        # 计算文本位置（居中）
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        x = (self.img_width - text_width) // 2
        y = (self.img_height - text_height) // 2
        
        # 绘制黑色文本
        draw.text((x, y), text, fill='black', font=font)
        
        # 应用模糊效果（模拟遗忘）
        if apply_blur and blur_radius > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        return img
    
    def _encode_text(self, text):
        """将文本编码为索引序列"""
        # [SOS] + text + [EOS] + padding
        indices = [self.SOS_TOKEN]
        for char in text:
            indices.append(self.char_to_idx[char])
        indices.append(self.EOS_TOKEN)
        
        # 填充到最大长度 (+2 for SOS and EOS)
        while len(indices) < self.max_length + 2:
            indices.append(self.PAD_TOKEN)
        
        return indices
    
    def decode_text(self, indices):
        """将索引序列解码为文本"""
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
        
        # 生成图像
        blur_radius = 0.0
        if self.apply_forgetting:
            # 根据遗忘强度计算模糊半径
            blur_radius = self.forgetting_strength * 3.0  # 最大模糊半径为3
        
        img = self._text_to_image(text, apply_blur=self.apply_forgetting, 
                                   blur_radius=blur_radius)
        
        # 转换为tensor并归一化
        img_array = np.array(img).transpose(2, 0, 1)  # HWC -> CHW
        img_tensor = torch.from_numpy(img_array).float() / 255.0
        
        # 编码文本
        target = torch.tensor(self._encode_text(text), dtype=torch.long)
        
        return img_tensor, target, text


def create_dataloaders(train_size=800, val_size=200, batch_size=32, 
                       apply_forgetting=False, forgetting_strength=0.0):
    """
    创建训练和验证数据加载器
    
    参数:
        train_size: 训练集大小
        val_size: 验证集大小
        batch_size: 批次大小
        apply_forgetting: 是否应用遗忘机制
        forgetting_strength: 遗忘强度
    """
    # 创建数据集
    train_dataset = TextImageDataset(
        num_samples=train_size,
        apply_forgetting=apply_forgetting,
        forgetting_strength=forgetting_strength
    )
    
    val_dataset = TextImageDataset(
        num_samples=val_size,
        apply_forgetting=apply_forgetting,
        forgetting_strength=forgetting_strength
    )
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0  # Windows上设置为0
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader, train_dataset.vocab_size


if __name__ == "__main__":
    # 测试数据生成器
    print("测试数据生成器...")
    
    # 创建数据集
    dataset = TextImageDataset(num_samples=10, apply_forgetting=False)
    print(f"词汇表大小: {dataset.vocab_size}")
    print(f"样本数量: {len(dataset)}")
    
    # 获取一个样本
    img, target, text = dataset[0]
    print(f"\n原始文本: {text}")
    print(f"编码后: {target.tolist()}")
    print(f"解码后: {dataset.decode_text(target.tolist())}")
    print(f"图像形状: {img.shape}")
    
    # 测试遗忘机制
    print("\n测试遗忘机制...")
    dataset_forget = TextImageDataset(num_samples=10, apply_forgetting=True, 
                                      forgetting_strength=0.5)
    img_forget, _, _ = dataset_forget[0]
    print(f"遗忘图像形状: {img_forget.shape}")
    
    # 保存示例图像
    from torchvision.utils import save_image
    save_image(img, "example_clear.png")
    save_image(img_forget, "example_blurred.png")
    print("\n已保存示例图像: example_clear.png, example_blurred.png")

