"""
Stage 2 Testing: Test on mixed dataset
Dataset contains all 4 blur patterns, all blur intensities (0.0-3.0), and clear images
This tests true generalization ability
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

from model import OCRModel
from evaluate import evaluate_model as eval_model_func


class MixedGeneralizationTestDataset(Dataset):
    """
    Mixed test dataset for generalization testing
    Contains:
    - All 4 blur patterns (uniform, progressive, reverse_progressive, random)
    - All blur intensities (0.0-3.0, step 0.2)
    - Random sampling from all combinations
    """
    
    def __init__(self, num_samples=1000, img_height=32, img_width=128, 
                 max_length=10, split='test'):
        self.num_samples = num_samples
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
        
        # Define all blur patterns
        self.blur_patterns = ['uniform', 'progressive', 'reverse_progressive', 'random']
        
        # Define all blur intensities (0.0-3.0, step 0.2)
        self.blur_intensities = [round(i * 0.2, 1) for i in range(16)]
        
        # Generate samples with random pattern and intensity assignments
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
        """
        Generate samples with random pattern and intensity assignments
        Each sample: (text, pattern, intensity)
        """
        text_pool = self._get_shared_text_pool()
        pool_subset = text_pool[2400:]  # Test set portion
        
        samples = []
        for _ in range(self.num_samples):
            text = random.choice(pool_subset)
            pattern = random.choice(self.blur_patterns)
            intensity = random.choice(self.blur_intensities)
            samples.append((text, pattern, intensity))
        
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
    
    def _apply_blur_pattern(self, img, pattern, intensity):
        """Apply blur pattern with given intensity"""
        if intensity == 0.0:
            return img  # Clear image
        
        if pattern == 'uniform':
            # Uniform blur
            blur_radius = intensity * 3.0
            if blur_radius > 0:
                img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            return img
        
        elif pattern == 'progressive':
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
                blur_radius = position_ratio * intensity * 3.0
                
                segment = img_array[:, x_start:x_end, :]
                segment_img = Image.fromarray(segment.astype(np.uint8))
                
                if blur_radius > 0.1:
                    segment_img = segment_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                
                result[:, x_start:x_end, :] = np.array(segment_img)
            
            return Image.fromarray(result.astype(np.uint8))
        
        elif pattern == 'reverse_progressive':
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
                blur_radius = position_ratio * intensity * 3.0
                
                segment = img_array[:, x_start:x_end, :]
                segment_img = Image.fromarray(segment.astype(np.uint8))
                
                if blur_radius > 0.1:
                    segment_img = segment_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                
                result[:, x_start:x_end, :] = np.array(segment_img)
            
            return Image.fromarray(result.astype(np.uint8))
        
        elif pattern == 'random':
            # Random segmented blur
            img_array = np.array(img).astype(np.float32)
            h, w, c = img_array.shape
            result = np.zeros_like(img_array)
            
            num_segments = 8
            segment_width = w // num_segments
            
            for i in range(num_segments):
                x_start = i * segment_width
                x_end = (i + 1) * segment_width if i < num_segments - 1 else w
                
                blur_radius = random.choice([0.0, 0.5, 1.0, 1.5, 2.0]) * intensity
                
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
        text, pattern, intensity = self.samples[idx]
        img = self._text_to_image(text)
        img = self._apply_blur_pattern(img, pattern, intensity)
        
        img_array = np.array(img).transpose(2, 0, 1)
        img_tensor = torch.from_numpy(img_array).float() / 255.0
        target = torch.tensor(self._encode_text(text), dtype=torch.long)
        
        return img_tensor, target, text
    
    def get_sample_info(self, idx):
        """Get pattern and intensity info for a sample"""
        return self.samples[idx]


def test_on_mixed_dataset(model_path, num_samples=1000, device='cpu'):
    """
    Test model on mixed generalization dataset
    """
    print("\n" + "=" * 60)
    print("Stage 2: Mixed Dataset Generalization Test")
    print("=" * 60)
    
    # Load model
    print("\nLoading model...")
    checkpoint = torch.load(model_path, weights_only=False, map_location=device)
    
    if 'config' in checkpoint:
        config = checkpoint['config']
        trained_pattern = config.get('pattern', 'unknown')
    else:
        trained_pattern = 'unknown'
    
    print(f"Trained on pattern: {trained_pattern}")
    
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
    
    # Create mixed test dataset
    print(f"\nCreating mixed test dataset...")
    print(f"  Samples: {num_samples}")
    print(f"  Patterns: All 4 (uniform, progressive, reverse, random)")
    print(f"  Intensities: 0.0-3.0 (16 levels, randomly sampled)")
    print(f"  Goal: Test true generalization ability")
    
    test_dataset = MixedGeneralizationTestDataset(
        num_samples=num_samples,
        split='test'
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )
    
    print("\nRunning evaluation...")
    metrics = eval_model_func(model, test_loader, device, test_dataset)
    
    print("\n" + "=" * 60)
    print("Results on Mixed Dataset")
    print("=" * 60)
    print(f"Character Accuracy: {metrics['char_accuracy']:.2%}")
    print(f"Sequence Accuracy: {metrics['seq_accuracy']:.2%}")
    print(f"Average Edit Distance: {metrics['avg_edit_distance']:.3f}")
    
    # Analyze by pattern
    print("\n" + "-" * 60)
    print("Breakdown by Blur Pattern:")
    print("-" * 60)
    
    pattern_stats = analyze_by_pattern(model, test_dataset, device)
    
    for pattern, stats in pattern_stats.items():
        print(f"\n  {pattern.upper()}:")
        print(f"    Samples: {stats['count']}")
        print(f"    Accuracy: {stats['accuracy']:.2%}")
    
    # Analyze by intensity
    print("\n" + "-" * 60)
    print("Breakdown by Blur Intensity:")
    print("-" * 60)
    
    intensity_stats = analyze_by_intensity(model, test_dataset, device)
    
    for intensity, stats in sorted(intensity_stats.items()):
        print(f"  Blur {intensity:.1f}: {stats['accuracy']:.2%} ({stats['count']} samples)")
    
    # Save results
    save_dir = os.path.dirname(model_path)
    results_path = os.path.join(save_dir, 'mixed_dataset_results.json')
    
    results = {
        'trained_pattern': trained_pattern,
        'overall_metrics': {
            'char_accuracy': metrics['char_accuracy'],
            'seq_accuracy': metrics['seq_accuracy'],
            'edit_distance': metrics['avg_edit_distance']
        },
        'by_pattern': pattern_stats,
        'by_intensity': {str(k): v for k, v in intensity_stats.items()}
    }
    
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n[SAVED] Results: {results_path}")
    print("=" * 60)
    
    return results


def analyze_by_pattern(model, dataset, device):
    """Analyze performance breakdown by blur pattern"""
    model.eval()
    
    pattern_results = {
        'uniform': {'correct': 0, 'total': 0},
        'progressive': {'correct': 0, 'total': 0},
        'reverse_progressive': {'correct': 0, 'total': 0},
        'random': {'correct': 0, 'total': 0}
    }
    
    with torch.no_grad():
        for idx in range(len(dataset)):
            img_tensor, target, text = dataset[idx]
            _, pattern, _ = dataset.get_sample_info(idx)
            
            img_tensor = img_tensor.unsqueeze(0).to(device)
            
            # Greedy decode
            prediction = model.greedy_decode(
                img_tensor, 
                max_len=10,
                sos_token=dataset.SOS_TOKEN,
                eos_token=dataset.EOS_TOKEN,
                device=device
            )
            
            pred_text = dataset.decode_text(prediction[0].cpu().numpy())
            
            if pred_text == text:
                pattern_results[pattern]['correct'] += 1
            pattern_results[pattern]['total'] += 1
    
    # Calculate stats
    stats = {}
    for pattern, result in pattern_results.items():
        stats[pattern] = {
            'count': result['total'],
            'accuracy': result['correct'] / result['total'] if result['total'] > 0 else 0
        }
    
    return stats


def analyze_by_intensity(model, dataset, device):
    """Analyze performance breakdown by blur intensity"""
    model.eval()
    
    intensity_results = {}
    
    with torch.no_grad():
        for idx in range(len(dataset)):
            img_tensor, target, text = dataset[idx]
            _, _, intensity = dataset.get_sample_info(idx)
            
            if intensity not in intensity_results:
                intensity_results[intensity] = {'correct': 0, 'total': 0}
            
            img_tensor = img_tensor.unsqueeze(0).to(device)
            
            # Greedy decode
            prediction = model.greedy_decode(
                img_tensor, 
                max_len=10,
                sos_token=dataset.SOS_TOKEN,
                eos_token=dataset.EOS_TOKEN,
                device=device
            )
            
            pred_text = dataset.decode_text(prediction[0].cpu().numpy())
            
            if pred_text == text:
                intensity_results[intensity]['correct'] += 1
            intensity_results[intensity]['total'] += 1
    
    # Calculate stats
    stats = {}
    for intensity, result in intensity_results.items():
        stats[intensity] = {
            'count': result['total'],
            'accuracy': result['correct'] / result['total'] if result['total'] > 0 else 0
        }
    
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--num_samples', type=int, default=1000)
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args()
    
    test_on_mixed_dataset(args.model_path, args.num_samples, args.device)


if __name__ == '__main__':
    main()

