"""
轻量级 OCR 模型：CNN编码器 + Transformer解码器
用于验证视觉压缩和遗忘机制
"""
import torch
import torch.nn as nn
import math


class CNNEncoder(nn.Module):
    """
    轻量级CNN编码器：提取图像特征
    输入: [batch, 3, H, W]
    输出: [batch, seq_len, d_model]
    """
    def __init__(self, d_model=256):
        super(CNNEncoder, self).__init__()
        
        # 三层卷积网络
        # 输入: [B, 3, 32, 128]
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # -> [B, 64, 16, 64]
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # -> [B, 128, 8, 32]
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))  # -> [B, 256, 4, 32]
        )
        
        # 投影到transformer维度
        self.projection = nn.Linear(256 * 4, d_model)
        
    def forward(self, x):
        """
        参数:
            x: 输入图像 [batch, 3, H, W]
        返回:
            features: 特征序列 [batch, seq_len, d_model]
        """
        # 通过卷积层
        x = self.conv1(x)  # [B, 64, 16, 64]
        x = self.conv2(x)  # [B, 128, 8, 32]
        x = self.conv3(x)  # [B, 256, 4, 32]
        
        # 重塑为序列: [B, 256, 4, 32] -> [B, 32, 256*4]
        batch_size, channels, height, width = x.size()
        x = x.permute(0, 3, 1, 2)  # [B, 32, 256, 4]
        x = x.reshape(batch_size, width, channels * height)  # [B, 32, 1024]
        
        # 投影到d_model维度
        x = self.projection(x)  # [B, 32, d_model]
        
        return x


class PositionalEncoding(nn.Module):
    """位置编码"""
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        参数:
            x: [batch, seq_len, d_model]
        """
        return x + self.pe[:, :x.size(1), :]


class TransformerDecoder(nn.Module):
    """
    Transformer解码器：生成文本序列
    """
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=3, 
                 dim_feedforward=512, dropout=0.1, max_len=20):
        super(TransformerDecoder, self).__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        # 词嵌入
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        
        # Transformer解码器层
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, 
            num_layers=num_layers
        )
        
        # 输出层
        self.fc_out = nn.Linear(d_model, vocab_size)
        
    def forward(self, tgt, memory, tgt_mask=None, tgt_key_padding_mask=None,
                memory_attention_weights=None):
        """
        参数:
            tgt: 目标序列 [batch, tgt_len]
            memory: 编码器输出 [batch, src_len, d_model]
            tgt_mask: 目标序列mask（因果mask）
            tgt_key_padding_mask: 目标序列padding mask
            memory_attention_weights: 记忆衰减权重（用于遗忘机制）
        返回:
            output: 预测logits [batch, tgt_len, vocab_size]
        """
        # 词嵌入和位置编码
        tgt_emb = self.embedding(tgt) * math.sqrt(self.d_model)
        tgt_emb = self.pos_encoder(tgt_emb)
        
        # 如果使用记忆衰减权重（遗忘机制）
        if memory_attention_weights is not None:
            # 应用衰减权重到memory
            # memory_attention_weights: [batch, src_len] or [src_len]
            if len(memory_attention_weights.shape) == 1:
                memory_attention_weights = memory_attention_weights.unsqueeze(0)
            memory = memory * memory_attention_weights.unsqueeze(-1)
        
        # Transformer解码
        output = self.transformer_decoder(
            tgt_emb, 
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        
        # 输出投影
        output = self.fc_out(output)
        
        return output
    
    def generate_square_subsequent_mask(self, sz):
        """生成因果mask（防止看到未来的token）"""
        mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
        return mask


class OCRModel(nn.Module):
    """
    完整的OCR模型：CNN编码器 + Transformer解码器
    """
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=3,
                 dim_feedforward=512, dropout=0.1, max_len=20):
        super(OCRModel, self).__init__()
        
        self.encoder = CNNEncoder(d_model=d_model)
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len
        )
        
    def forward(self, src, tgt, tgt_mask=None, tgt_key_padding_mask=None,
                memory_attention_weights=None):
        """
        参数:
            src: 输入图像 [batch, 3, H, W]
            tgt: 目标序列 [batch, tgt_len]
            tgt_mask: 目标序列mask
            tgt_key_padding_mask: 目标序列padding mask
            memory_attention_weights: 记忆衰减权重（遗忘机制）
        返回:
            output: 预测logits [batch, tgt_len, vocab_size]
        """
        # 编码图像
        memory = self.encoder(src)
        
        # 解码生成文本
        output = self.decoder(
            tgt, 
            memory, 
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_attention_weights=memory_attention_weights
        )
        
        return output
    
    def greedy_decode(self, src, max_len, sos_token, eos_token, 
                      memory_attention_weights=None, device='cuda'):
        """
        贪婪解码：逐步生成文本
        
        参数:
            src: 输入图像 [batch, 3, H, W]
            max_len: 最大生成长度
            sos_token: 起始token
            eos_token: 结束token
            memory_attention_weights: 记忆衰减权重
            device: 设备
        返回:
            predictions: 预测的token序列 [batch, max_len]
        """
        batch_size = src.size(0)
        
        # 编码图像
        memory = self.encoder(src)
        
        # 应用记忆衰减（如果有）
        if memory_attention_weights is not None:
            if len(memory_attention_weights.shape) == 1:
                memory_attention_weights = memory_attention_weights.unsqueeze(0)
            memory = memory * memory_attention_weights.unsqueeze(-1)
        
        # 初始化输出序列（从SOS开始）
        ys = torch.ones(batch_size, 1).fill_(sos_token).long().to(device)
        
        for i in range(max_len - 1):
            # 生成因果mask
            tgt_mask = self.decoder.generate_square_subsequent_mask(ys.size(1)).to(device)
            
            # 解码
            out = self.decoder(ys, memory, tgt_mask=tgt_mask)
            
            # 获取最后一个位置的预测
            prob = out[:, -1, :]
            next_word = prob.argmax(dim=-1).unsqueeze(1)
            
            # 拼接到输出序列
            ys = torch.cat([ys, next_word], dim=1)
            
            # 如果所有序列都生成了EOS，提前停止
            if (next_word == eos_token).all():
                break
        
        return ys


def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 测试模型
    print("测试OCR模型...")
    
    # 创建模型
    vocab_size = 39  # 10 digits + 26 lowercase + 3 special tokens
    model = OCRModel(vocab_size=vocab_size, d_model=256, nhead=4, num_layers=3)
    
    print(f"模型参数量: {count_parameters(model):,}")
    
    # 测试前向传播
    batch_size = 4
    src = torch.randn(batch_size, 3, 32, 128)  # 图像
    tgt = torch.randint(0, vocab_size, (batch_size, 12))  # 目标序列
    
    # 生成mask
    tgt_mask = model.decoder.generate_square_subsequent_mask(tgt.size(1))
    
    # 前向传播
    output = model(src, tgt, tgt_mask=tgt_mask)
    print(f"输出形状: {output.shape}")  # [batch, tgt_len, vocab_size]
    
    # 测试贪婪解码
    predictions = model.greedy_decode(src, max_len=12, sos_token=1, 
                                      eos_token=2, device='cpu')
    print(f"预测序列形状: {predictions.shape}")  # [batch, max_len]
    
    print("\n测试成功！")

