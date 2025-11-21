"""
Stage 1 Testing: Comprehensive test on 4 blur patterns x 16 blur intensities
Test the model trained on clear images
Blur intensities: 0.0 to 3.0 with 0.2 step
"""
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFilter, ImageDraw, ImageFont
import numpy as np
import random
import string
import json
import argparse
import os
import matplotlib.pyplot as plt

from model import OCRModel
from evaluate import evaluate_model as eval_model_func


class ComprehensiveBlurTestDataset(Dataset):
    """
    Comprehensive blur test dataset
    Supports 4 blur patterns x multiple blur intensities
    """
    
    def __init__(self, num_samples=500, blur_pattern='uniform', blur_strength=0.0,
                 img_height=32, img_width=128, max_length=10, split='test'):
        self.num_samples = num_samples
        self.blur_pattern = blur_pattern
        self.blur_strength = blur_strength
        self.img_height = img_height
        self.img_width = img_width
        self.max_length = max_length
        self.split = split
        
        self.vocabulary = string.digits + string.ascii_lowercase
        self.char_to_idx = {char: idx + 3 for idx, char in enumerate(self.vocabulary)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.PAD_TOKEN = 0
        self.SOS_TOKEN = 1
        self.EOS_TOKEN = 2
        self.vocab_size = len(self.vocabulary) + 3
        
        self.samples = self._generate_samples()
        
        try:
            self.font = ImageFont.truetype("arial.ttf", 20)
        except:
            try:
                self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
            except:
                self.font = ImageFont.load_default()
    
    _SHARED_TEXT_POOL = None
    _TEXT_POOL_SIZE = 3000
    
    @classmethod
    def _get_shared_text_pool(cls):
        if cls._SHARED_TEXT_POOL is None:
            random_state = random.getstate()
            random.seed(42)
            cls._SHARED_TEXT_POOL = []
            for _ in range(cls._TEXT_POOL_SIZE):
                length = random.randint(3, 10)
                text = ''.join(random.choices(string.digits + string.ascii_lowercase, k=length))
                cls._SHARED_TEXT_POOL.append(text)
            random.setstate(random_state)
        return cls._SHARED_TEXT_POOL
    
    def _generate_samples(self):
        text_pool = self._get_shared_text_pool()
        pool_subset = text_pool[2400:]  # 使用测试集部分
        samples = random.choices(pool_subset, k=self.num_samples)
        return samples
    
    def _text_to_image(self, text):
        img = Image.new('RGB', (self.img_width, self.img_height), color='white')
        draw = ImageDraw.Draw(img)
        
        bbox = draw.textbbox((0, 0), text, font=self.font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        x = (self.img_width - text_width) // 2
        y = (self.img_height - text_height) // 2
        
        draw.text((x, y), text, fill='black', font=self.font)
        return img
    
    def _apply_blur_pattern(self, img):
        """Apply different blur patterns"""
        if self.blur_strength == 0.0:
            return img  # Clear image
        
        if self.blur_pattern == 'uniform':
            # Uniform blur
            blur_radius = self.blur_strength * 3.0
            if blur_radius > 0:
                img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            return img
        
        elif self.blur_pattern == 'progressive':
            # Progressive: blurry start -> clear end
            img_array = np.array(img).astype(np.float32)
            h, w, c = img_array.shape
            result = np.zeros_like(img_array)
            
            num_segments = 8
            segment_width = w // num_segments
            
            for i in range(num_segments):
                x_start = i * segment_width
                x_end = (i + 1) * segment_width if i < num_segments - 1 else w
                
                position_ratio = 1.0 - (i / num_segments)
                blur_radius = position_ratio * self.blur_strength * 3.0
                
                segment = img_array[:, x_start:x_end, :]
                segment_img = Image.fromarray(segment.astype(np.uint8))
                
                if blur_radius > 0.1:
                    segment_img = segment_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                
                result[:, x_start:x_end, :] = np.array(segment_img)
            
            return Image.fromarray(result.astype(np.uint8))
        
        elif self.blur_pattern == 'reverse_progressive':
            # Reverse progressive: clear start -> blurry end
            img_array = np.array(img).astype(np.float32)
            h, w, c = img_array.shape
            result = np.zeros_like(img_array)
            
            num_segments = 8
            segment_width = w // num_segments
            
            for i in range(num_segments):
                x_start = i * segment_width
                x_end = (i + 1) * segment_width if i < num_segments - 1 else w
                
                position_ratio = i / num_segments
                blur_radius = position_ratio * self.blur_strength * 3.0
                
                segment = img_array[:, x_start:x_end, :]
                segment_img = Image.fromarray(segment.astype(np.uint8))
                
                if blur_radius > 0.1:
                    segment_img = segment_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                
                result[:, x_start:x_end, :] = np.array(segment_img)
            
            return Image.fromarray(result.astype(np.uint8))
        
        elif self.blur_pattern == 'random':
            # Random segmented blur
            img_array = np.array(img).astype(np.float32)
            h, w, c = img_array.shape
            result = np.zeros_like(img_array)
            
            num_segments = 8
            segment_width = w // num_segments
            
            for i in range(num_segments):
                x_start = i * segment_width
                x_end = (i + 1) * segment_width if i < num_segments - 1 else w
                
                blur_radius = random.choice([0.0, 0.5, 1.0, 1.5, 2.0]) * self.blur_strength
                
                segment = img_array[:, x_start:x_end, :]
                segment_img = Image.fromarray(segment.astype(np.uint8))
                
                if blur_radius > 0.1:
                    segment_img = segment_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                
                result[:, x_start:x_end, :] = np.array(segment_img)
            
            return Image.fromarray(result.astype(np.uint8))
        
        return img
    
    def _encode_text(self, text):
        encoded = [self.SOS_TOKEN]
        encoded.extend([self.char_to_idx[char] for char in text])
        encoded.append(self.EOS_TOKEN)
        
        while len(encoded) < self.max_length + 2:
            encoded.append(self.PAD_TOKEN)
        
        return encoded[:self.max_length + 2]
    
    def decode_text(self, indices):
        chars = []
        for idx in indices:
            if idx == self.EOS_TOKEN:
                break
            if idx in self.idx_to_char:
                chars.append(self.idx_to_char[idx])
        return ''.join(chars)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        text = self.samples[idx]
        img = self._text_to_image(text)
        img = self._apply_blur_pattern(img)
        
        img_array = np.array(img).transpose(2, 0, 1)
        img_tensor = torch.from_numpy(img_array).float() / 255.0
        target = torch.tensor(self._encode_text(text), dtype=torch.long)
        
        return img_tensor, target, text


def test_comprehensive(model_path, num_samples=500, device='cpu'):
    """
    Comprehensive test: 4 blur patterns x 16 blur intensities (0.0-3.0, step 0.2)
    """
    print("\n" + "=" * 60)
    print("Stage 1 Comprehensive Test: 4 patterns x 7 intensities")
    print("=" * 60)
    
    # Load model
    print("\nLoading model...")
    checkpoint = torch.load(model_path, weights_only=False, map_location=device)
    
    if 'config' in checkpoint:
        config = checkpoint['config']
        vocab_size = 39
    else:
        vocab_size = 39
    
    model = OCRModel(
        vocab_size=vocab_size,
        d_model=256,
        nhead=4,
        num_layers=3,
        dim_feedforward=512,
        dropout=0.1
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("[SUCCESS] Model loaded")
    
    # Define test configuration
    blur_patterns = [
        ('uniform', 'Uniform Blur', '████████'),
        ('progressive', 'Progressive (Left blur->Right clear)', '███▓▒░░░'),
        ('reverse_progressive', 'Reverse Progressive (Left clear->Right blur)', '░░░▒▓███'),
        ('random', 'Random Segmented', '█░█▒░█▒░')
    ]
    
    # Generate blur strengths from 0.0 to 3.0 with 0.2 step
    blur_strengths = [(round(i * 0.2, 1), f'Blur_{round(i * 0.2, 1)}') for i in range(16)]
    # This creates: (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0)
    
    print(f"\nTest configuration:")
    print(f"  Blur patterns: {len(blur_patterns)}")
    print(f"  Blur intensities: {len(blur_strengths)} (0.0 to 3.0, step 0.2)")
    print(f"  Total tests: {len(blur_patterns) * len(blur_strengths)}")
    print(f"  Samples per test: {num_samples}")
    print("=" * 60)
    
    # Run tests
    results = {}
    
    for pattern_name, pattern_desc, pattern_visual in blur_patterns:
        print(f"\n{'='*60}")
        print(f"Testing pattern: {pattern_desc} {pattern_visual}")
        print(f"{'='*60}")
        
        results[pattern_name] = {}
        
        for strength, strength_name in blur_strengths:
            print(f"\n  Intensity: {strength_name} (blur={strength})")
            
            # Create test dataset
            test_dataset = ComprehensiveBlurTestDataset(
                num_samples=num_samples,
                blur_pattern=pattern_name,
                blur_strength=strength,
                split='test'
            )
            
            test_loader = DataLoader(
                test_dataset,
                batch_size=32,
                shuffle=False,
                num_workers=0
            )
            
            # Evaluate
            metrics = eval_model_func(model, test_loader, device, test_dataset)
            
            results[pattern_name][strength_name] = {
                'blur_strength': strength,
                'char_accuracy': metrics['char_accuracy'],
                'seq_accuracy': metrics['seq_accuracy'],
                'edit_distance': metrics['avg_edit_distance']
            }
            
            print(f"    Char accuracy: {metrics['char_accuracy']:.2%}")
            print(f"    Seq accuracy: {metrics['seq_accuracy']:.2%}")
    
    # Save results
    save_dir = os.path.dirname(model_path)
    results_path = os.path.join(save_dir, 'comprehensive_test_results.json')
    
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print("\n" + "=" * 60)
    print("Testing completed!")
    print(f"Results saved: {results_path}")
    print("=" * 60)
    
    # Generate visualization
    plot_comprehensive_results(results, blur_strengths, blur_patterns, save_dir)
    
    # Print summary
    print_summary(results, blur_patterns, blur_strengths)
    
    return results


def plot_comprehensive_results(results, blur_strengths, blur_patterns, save_dir):
    """Visualize all test results"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left plot: Accuracy curves
    ax1 = axes[0]
    
    colors = {'uniform': 'blue', 'progressive': 'orange', 
              'reverse_progressive': 'green', 'random': 'purple'}
    
    for pattern_name, pattern_desc, _ in blur_patterns:
        x_data = []
        y_data = []
        
        for strength, strength_name in blur_strengths:
            if strength_name in results[pattern_name]:
                x_data.append(strength)
                y_data.append(results[pattern_name][strength_name]['char_accuracy'] * 100)
        
        ax1.plot(x_data, y_data, marker='o', linewidth=2, markersize=8,
                label=pattern_desc, color=colors[pattern_name])
    
    ax1.set_xlabel('Blur Strength', fontsize=12)
    ax1.set_ylabel('Character Accuracy (%)', fontsize=12)
    ax1.set_title('OCR Accuracy vs. Blur Strength (4 Patterns)', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10, loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 100])
    
    # Right plot: Heatmap
    ax2 = axes[1]
    
    heatmap_data = []
    pattern_labels = []
    
    for pattern_name, pattern_desc, _ in blur_patterns:
        row = []
        pattern_labels.append(pattern_desc.split('(')[0])
        
        for strength, strength_name in blur_strengths:
            if strength_name in results[pattern_name]:
                row.append(results[pattern_name][strength_name]['char_accuracy'] * 100)
            else:
                row.append(0)
        
        heatmap_data.append(row)
    
    im = ax2.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
    
    ax2.set_xticks(range(len(blur_strengths)))
    ax2.set_xticklabels([f'{s:.1f}' for s, _ in blur_strengths], fontsize=10)
    ax2.set_yticks(range(len(blur_patterns)))
    ax2.set_yticklabels(pattern_labels, fontsize=10)
    
    ax2.set_xlabel('Blur Strength', fontsize=12)
    ax2.set_ylabel('Blur Pattern', fontsize=12)
    ax2.set_title('Accuracy Heatmap', fontsize=14, fontweight='bold')
    
    # Add values
    for i in range(len(blur_patterns)):
        for j in range(len(blur_strengths)):
            text = ax2.text(j, i, f'{heatmap_data[i][j]:.1f}',
                           ha="center", va="center", color="black", fontsize=9)
    
    plt.colorbar(im, ax=ax2, label='Accuracy (%)')
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'comprehensive_test_results.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[SAVED] Visualization: {save_path}")
    plt.close()


def print_summary(results, blur_patterns, blur_strengths):
    """Print test summary"""
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    # Find inflection points
    print("\n1. Inflection Point Analysis:")
    for pattern_name, pattern_desc, _ in blur_patterns:
        print(f"\n  {pattern_desc}:")
        prev_acc = None
        for strength, strength_name in blur_strengths:
            if strength_name in results[pattern_name]:
                acc = results[pattern_name][strength_name]['char_accuracy']
                if prev_acc is not None:
                    drop = prev_acc - acc
                    if drop > 0.05:  # Drop > 5%
                        print(f"    [WARNING] {strength_name} (blur={strength}): {acc:.2%} (drop {drop:.2%})")
                prev_acc = acc
    
    # Best and worst patterns
    print("\n2. Pattern Robustness Ranking:")
    avg_accuracies = {}
    for pattern_name, pattern_desc, _ in blur_patterns:
        accs = [results[pattern_name][sn]['char_accuracy'] 
                for _, sn in blur_strengths if sn in results[pattern_name]]
        avg_accuracies[pattern_desc] = np.mean(accs)
    
    sorted_patterns = sorted(avg_accuracies.items(), key=lambda x: x[1], reverse=True)
    for i, (pattern, avg_acc) in enumerate(sorted_patterns, 1):
        print(f"  {i}. {pattern}: {avg_acc:.2%}")
    
    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--num_samples', type=int, default=500)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    
    test_comprehensive(args.model_path, args.num_samples, args.device)


if __name__ == '__main__':
    main()

