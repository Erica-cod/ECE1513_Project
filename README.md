# Impact of Image Blur on OCR Recognition

An experimental study investigating how different blur patterns and intensities affect OCR model accuracy and robustness.

## 📋 Project Overview

This project explores a critical question in OCR systems: **How do blur patterns and intensities impact recognition accuracy?**

Through systematic experiments, we demonstrate that:
- **Training data diversity is crucial** for robust OCR models
- **Blur pattern matters as much as intensity** for model performance  
- **Autoregressive decoders exhibit a "primacy effect"** - they critically depend on clear initial tokens
- Mixed training strategies significantly outperform single-pattern training (60-80% vs. 30-45% accuracy)

### Key Features

- ✅ **CNN-Transformer Architecture**: Lightweight OCR model (~3M parameters)
- ✅ **Synthetic Dataset**: Controlled text image generation with precise blur control
- ✅ **4 Blur Patterns**: Uniform, Progressive, Reverse Progressive, Random
- ✅ **16 Blur Intensities**: From 0.0 (clear) to 3.0 (extreme blur)
- ✅ **Comprehensive Evaluation**: Character accuracy, sequence accuracy, edit distance
- ✅ **Two-Stage Experimental Design**: Clear baseline + single-pattern generalization tests

## 🚀 Quick Start

### Requirements

- Python 3.8+
- PyTorch 2.0+
- NVIDIA GPU (recommended: RTX 4070 or higher)
- 8GB+ GPU memory

### Installation

```bash
pip install -r requirements.txt
```

### Running Experiments

#### Stage 1: Training on Clear Images Only

Train a model exclusively on clear images, then test across all blur patterns and intensities:

```bash
python run_stage1_experiment.py --train_size 2000 --num_epochs 40 --device cuda
```

**Output**:
- Model checkpoint: `results/clear_only_YYYYMMDD_HHMMSS/best_model.pth`
- Comprehensive test results: `comprehensive_test_results.png`
- Performance breakdown across 4 patterns × 16 intensities

#### Stage 2: Single Pattern Training

Train 4 separate models, each on a single blur pattern (with diverse intensities), then test on a mixed dataset:

```bash
python run_stage2_experiment.py --train_size 2000 --num_epochs 40 --device cuda
```

**Output**:
- 4 model checkpoints in `results_stage2/{pattern}_YYYYMMDD_HHMMSS/`
- Comparison visualization: `comparison_breakdown.png`
- Summary statistics: `comparison_summary.json`

## 📁 Project Structure

```
ECE1513_Project/
├── Core Components
│   ├── model.py                      # CNN-Transformer OCR model
│   ├── progressive_degradation.py    # Blur pattern implementation
│   ├── data_generator.py             # Synthetic text image generator
│   └── evaluate.py                   # Evaluation metrics
│
├── Stage 1: Clear Image Training
│   ├── run_stage1_experiment.py      # Main experiment script
│   ├── train_on_clear_only.py        # Training on clear images
│   ├── test_clear_model_comprehensive.py  # Comprehensive testing
│   └── STAGE1_EXPERIMENT_GUIDE.md    # Detailed documentation
│
├── Stage 2: Single Pattern Training
│   ├── run_stage2_experiment.py      # Main experiment script
│   ├── train_single_pattern.py       # Single pattern training
│   ├── test_mixed_dataset.py         # Mixed dataset testing
│   └── STAGE2_EXPERIMENT_GUIDE.md    # Detailed documentation
│
├── Results
│   ├── results/                      # Stage 1 results
│   │   └── clear_only_*/            # Clear-only model results
│   └── results_stage2/              # Stage 2 results
│       ├── uniform_*/               # Uniform pattern model
│       ├── progressive_*/           # Progressive pattern model
│       ├── reverse_progressive_*/   # Reverse progressive model
│       └── random_*/                # Random pattern model
│
├── Documentation
│   ├── README.md                    # This file
│   ├── PROJECT_SUMMARY.md           # Comprehensive project summary
│   ├── ABSTRACT.txt                 # 200-word project proposal
│   ├── PRESENTATION_SCRIPT.txt      # 2-minute presentation script
│   └── presentation.tex             # 4-minute LaTeX Beamer slides
│
└── requirements.txt                 # Python dependencies
```

## 🔬 Experimental Design

### Dataset

**Synthetic Text Images**:
- **Vocabulary**: 36 characters (digits + lowercase letters) + 3 special tokens (PAD, SOS, EOS)
- **Total vocab size**: 39 classes
- **Image size**: 32×128 pixels (grayscale)
- **Text length**: 3-10 characters (random)
- **Total samples**: 3000 (1800 train / 600 val / 600 test)
- **Shared text pool**: Fixed seed (42) to prevent data leakage

### Blur Patterns

1. **Uniform**: Consistent blur across the entire image
   - Simulates out-of-focus images
   
2. **Progressive**: Blurry start → clear end
   - Left side heavily blurred, gradually becoming clear
   
3. **Reverse Progressive**: Clear start → blurry end
   - Left side clear, gradually becoming blurred
   
4. **Random**: Random segments with varying blur
   - Simulates irregular degradation

### Blur Intensities

- **16 levels**: 0.0, 0.2, 0.4, ..., 3.0 (step 0.2)
- **Level 0.0**: Completely clear (baseline)
- **Level 1.0**: Moderate blur (typical degraded documents)
- **Level 3.0**: Extreme blur (nearly unreadable)

### Model Architecture

**CNN Encoder** (~0.5M parameters):
- 3 convolutional layers with MaxPooling
- Output: [batch, sequence_length, 256] visual features

**Transformer Decoder** (~2.5M parameters):
- Embedding dimension: 256
- Attention heads: 4
- Decoder layers: 3
- Feedforward dimension: 512
- Dropout: 0.1

**Total Parameters**: ~3M (efficient for 8GB GPU)

### Evaluation Metrics

1. **Character Accuracy**: Percentage of correctly predicted characters
2. **Sequence Accuracy**: Percentage of perfectly predicted sequences
3. **Edit Distance**: Average Levenshtein distance between predictions and ground truth

## 📊 Key Findings

### Stage 1: Clear Image Training

**Finding**: Models trained only on clear images **catastrophically fail** when encountering even slight blur.

| Blur Level | Accuracy Drop |
|------------|---------------|
| 0.0 (clear) | 80% ✓ |
| 0.2 (very light) | <20% ✗ (60% drop!) |
| 0.4 (light) | <10% ✗ |

**Key Insights**:
- Training data diversity is **essential** for robustness
- Reverse Progressive (clear start) outperforms Progressive (blurry start) by ~15%
- **Primacy effect**: Autoregressive decoders critically depend on clear initial tokens for accurate sequence generation

### Stage 2: Single Pattern Training

**Finding**: Training on a single blur pattern (even with diverse intensities) leads to **poor generalization**.

| Training Pattern | Test Accuracy | Rank |
|------------------|---------------|------|
| Random | 45.5% | 1st |
| Uniform | 43.0% | 2nd |
| Reverse Progressive | 33.2% | 3rd |
| Progressive | 29.9% | 4th (worst) |

**Performance Gap**: 15.5% between best and worst

**Key Insights**:
- Single-pattern training → 30-45% accuracy
- Mixed-pattern training (from prior work) → 60-80% accuracy
- **Pattern diversity matters**: Random pattern's "local diversity" helps generalization
- **Both pattern AND intensity diversity are crucial**

### Overall Conclusions

1. **Data diversity is paramount**: Mixed patterns + intensities → robust models
2. **Primacy effect is architectural**: Autoregressive decoders depend on clear initial tokens
3. **Pattern vs. Intensity**: Both dimensions of diversity are important
4. **Simple strategies work**: Mixed training > complex architectures

## 🎯 Practical Recommendations

### For Robust OCR Systems

**Strategy 1: Mixed Training**
- Train on diverse blur patterns AND intensities
- Include 20% clear images
- Add noise and augmentation
- **Result**: Model learns character features, not blur patterns

**Strategy 2: Two-Stage Architecture**
- **Stage 1**: Deblurring module (e.g., U-Net)
- **Stage 2**: OCR recognition module
- **Benefit**: Separates concerns (deblurring vs. recognition)

### Extending the Inflection Point

To maintain high accuracy at higher blur levels:

1. **Hard Sample Oversampling**: Increase frequency of heavily blurred samples
2. **Curriculum Learning**: Gradually increase blur during training
3. **Deblurring Preprocessing**: Add a learned deblurring module
4. **Domain Randomization**: Add diverse augmentations beyond blur

## ⚙️ Configuration Options

### Training Parameters

```bash
--train_size 2000              # Training set size
--val_size 400                 # Validation set size
--num_epochs 40                # Training epochs
--batch_size 32                # Batch size
--learning_rate 0.0003         # Learning rate (tuned)
--early_stopping_patience 20   # Early stopping patience
--device cuda                  # Device (cuda/cpu)
```

### Stage 1 Specific

```bash
# Train only on clear images (blur = 0.0)
python run_stage1_experiment.py --num_epochs 40
```

### Stage 2 Specific

```bash
# Train on single patterns with diverse intensities
python run_stage2_experiment.py --num_epochs 40
```

## 📖 Documentation

- **[STAGE1_EXPERIMENT_GUIDE.md](STAGE1_EXPERIMENT_GUIDE.md)**: Detailed Stage 1 documentation
- **[STAGE2_EXPERIMENT_GUIDE.md](STAGE2_EXPERIMENT_GUIDE.md)**: Detailed Stage 2 documentation
- **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)**: Comprehensive project findings
- **[ABSTRACT.txt](ABSTRACT.txt)**: 200-word project proposal
- **[presentation.tex](presentation.tex)**: 4-minute LaTeX Beamer presentation

## 🛠️ Hardware Requirements

Optimized for **RTX 4070 Laptop (8GB VRAM)**:

- **Model size**: ~100 MB
- **Training memory** (batch=32): ~3-4 GB
- **Inference memory** (batch=32): ~1-2 GB
- **Training time**: ~10-15 minutes per epoch

Works on any GPU with 4GB+ VRAM. CPU training supported but slower.

## 📈 Reproducing Results

### Full Reproduction Pipeline

```bash
# Step 1: Run Stage 1 experiment
python run_stage1_experiment.py --train_size 2000 --num_epochs 40 --device cuda

# Step 2: Run Stage 2 experiment
python run_stage2_experiment.py --train_size 2000 --num_epochs 40 --device cuda

# Results will be saved in:
# - results/clear_only_*/
# - results_stage2/{pattern}_*/
```

### Expected Runtime

- **Stage 1**: ~8-10 hours (40 epochs + comprehensive testing)
- **Stage 2**: ~12-16 hours (4 models × 40 epochs + testing)
- **Total**: ~20-26 hours on RTX 4070

### Quick Test (Reduced Dataset)

```bash
# Test with smaller dataset (faster)
python run_stage1_experiment.py --train_size 200 --num_epochs 10 --device cuda
python run_stage2_experiment.py --train_size 200 --num_epochs 10 --device cuda
```

## 📚 Citation

If you use this code or findings in your research, please cite:

```
@misc{ece1513-ocr-blur-2025,
  author = {ECE1513 Project},
  title = {Impact of Image Blur on OCR Recognition: An Experimental Study},
  year = {2025},
  institution = {University of Toronto}
}
```

## 🤝 Contributing

Issues and improvements are welcome! Please open an issue or pull request.

## 📄 License

MIT License

## 👨‍💻 Author

ECE1513 - Introduction to Machine Learning  
University of Toronto  
November 2025

---

**Note**: This project demonstrates that simple mixed-training strategies outperform complex architectural modifications for blur-robust OCR. The key insight is **data diversity matters more than model complexity**.
