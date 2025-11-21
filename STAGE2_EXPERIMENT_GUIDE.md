# Stage 2 Experiment Guide: Cross-Pattern Generalization Test

## Experimental Goal

**Research Question**: Do models learn blur **spatial patterns** or **abstract character features**?

If models learn spatial patterns → Poor cross-pattern generalization  
If models learn character features → Good cross-pattern generalization

---

## Experimental Design

### Training Phase
Train **4 separate models**, each on ONE blur pattern:

1. **Uniform Model**: Only sees uniform blur `████████`
2. **Progressive Model**: Only sees progressive blur `███▓▒░░░`
3. **Reverse Progressive Model**: Only sees reverse progressive `░░░▒▓███`
4. **Random Model**: Only sees random blur `█░█▒░█▒░`

**Key Point**: Each model trains with **diverse blur intensities** (0.0-3.0, step 0.2) but **only one spatial pattern**.

```
Uniform Model Training Data:
  ████████ blur=0.0
  ████████ blur=0.2
  ████████ blur=0.4
  ...
  ████████ blur=3.0
  
Progressive Model Training Data:
  ███▓▒░░░ blur=0.0 (max_blur=0.0)
  ███▓▒░░░ blur=0.2 (max_blur=0.2)
  ███▓▒░░░ blur=0.4 (max_blur=0.4)
  ...
  ███▓▒░░░ blur=3.0 (max_blur=3.0)
```

### Testing Phase
Test **each model** on a **single mixed dataset** containing:

- **All 4 blur patterns** mixed together
- **All blur intensities (0.0-3.0)** randomly sampled
- **Clear images** included
- **1000 samples** total

```
Mixed Test Dataset (1000 samples):
  Sample 1: "a3x9k"  Uniform       blur=0.4
  Sample 2: "m7n2p"  Progressive   blur=1.2
  Sample 3: "k5j8l"  Reverse       blur=0.0  (clear!)
  Sample 4: "q1w4e"  Random        blur=2.8
  Sample 5: "z9x7c"  Uniform       blur=1.6
  ...
  Sample 1000: "b8v5n"  Progressive  blur=0.8
```

This tests **true generalization ability** in a realistic scenario where:
- You don't know what blur pattern the input has
- You don't know what blur intensity the input has
- Some inputs are completely clear

---

## Expected Results

### Scenario 1: Models Learn Spatial Patterns (BAD)

```
Overall Performance on Mixed Dataset:

Training Pattern      Char Acc     
Uniform               68%          
Progressive           8%           ← Failed on other patterns!
Reverse               12%          ← Failed on other patterns!
Random                65%          

Average: 38%
Std Dev: 32%  ← Large variation!
```

**Interpretation**:
- Large performance variation across models
- Models trained on specific patterns (Progressive, Reverse) fail
- High standard deviation (>20%)
- **Conclusion**: Models overfitted to blur patterns, didn't learn characters

### Scenario 2: Models Learn Character Features (GOOD)

```
Overall Performance on Mixed Dataset:

Training Pattern      Char Acc
Uniform               72%
Progressive           69%
Reverse               74%
Random                71%

Average: 72%
Std Dev: 2%  ← Small variation!
```

**Interpretation**:
- All models perform similarly (~70-75%)
- Low standard deviation (<5%)
- All models handle mixed patterns well
- **Conclusion**: Models learned abstract character features!

---

## Quick Start

### Method 1: One-Click Run

```bash
# Run complete experiment (trains 4 models + tests all)
python run_stage2_experiment.py --device cuda

# This will take ~2-3 hours on GPU
```

### Method 2: Step-by-Step

#### Step 1: Train 4 Models

```bash
# Train Uniform model
python train_single_pattern.py --pattern uniform --device cuda

# Train Progressive model
python train_single_pattern.py --pattern progressive --device cuda

# Train Reverse Progressive model
python train_single_pattern.py --pattern reverse_progressive --device cuda

# Train Random model
python train_single_pattern.py --pattern random --device cuda
```

#### Step 2: Test Each Model on Mixed Dataset

```bash
# Test Uniform model
python test_mixed_dataset.py \
    --model_path results_stage2/uniform_YYYYMMDD_HHMMSS/best_model.pth \
    --num_samples 1000 \
    --device cuda

# Test Progressive model
python test_mixed_dataset.py \
    --model_path results_stage2/progressive_YYYYMMDD_HHMMSS/best_model.pth \
    --num_samples 1000 \
    --device cuda

# ... repeat for Reverse and Random
```

---

## Output Files

### Per-Model Outputs

In `results_stage2/{pattern}_YYYYMMDD_HHMMSS/`:

1. **best_model.pth** - Trained model
2. **config.json** - Training configuration
3. **training_history.json** - Training curves
4. **mixed_dataset_results.json** - Test results on mixed dataset
   - Overall metrics (char_accuracy, seq_accuracy, edit_distance)
   - Breakdown by blur pattern
   - Breakdown by blur intensity

### Combined Outputs

In `results_stage2/`:

1. **comparison_summary.json** - Comparison of all 4 models
2. **comparison_breakdown.png** - Visualization (2 plots)
   - Left: Overall performance comparison
   - Right: Performance breakdown by test pattern

---

## Result Analysis

### 1. Overall Performance Comparison

Look at `comparison_summary.json`:

```json
{
  "overall_results": {
    "uniform": {"char_accuracy": 0.72, "seq_accuracy": 0.61, ...},
    "progressive": {"char_accuracy": 0.69, "seq_accuracy": 0.58, ...},
    "reverse_progressive": {"char_accuracy": 0.74, "seq_accuracy": 0.63, ...},
    "random": {"char_accuracy": 0.71, "seq_accuracy": 0.60, ...}
  },
  "statistics": {
    "mean_accuracy": 0.715,
    "std_accuracy": 0.020,
    "best_pattern": "reverse_progressive",
    "worst_pattern": "progressive",
    "gap": 0.05
  }
}
```

### 2. Key Metrics

**Mean Accuracy**: Average performance across all 4 models
```
Mean = (0.72 + 0.69 + 0.74 + 0.71) / 4 = 0.715 (71.5%)
```

**Standard Deviation**: How much models vary
```
Std = 0.020 (2%)
```

**Performance Gap**: Difference between best and worst
```
Gap = 0.74 - 0.69 = 0.05 (5%)
```

**Interpretation**:
- Std < 5%: **Excellent** - All models perform similarly
- Std 5-10%: **Good** - Reasonable consistency
- Std > 10%: **Poor** - Models are pattern-dependent

---

## Comparison with Stage 1

| Aspect | Stage 1 (Clear Only) | Stage 2 (Single Pattern) |
|--------|---------------------|-------------------------|
| **Training Diversity** | None (blur=0.0) | High (blur=0.0-3.0) |
| **Pattern Diversity** | None | None (one pattern only) |
| **Expected Result** | Complete failure | Good within pattern, poor across patterns? |
| **Key Finding** | Need blur diversity | Test if spatial pattern matters |

**Hypothesis**: 
- Stage 1 showed blur intensity diversity is critical
- Stage 2 tests if blur **spatial pattern** diversity is also critical

---

## Time Estimates

- **Training (per model)**: 20-40 min (GPU) / 2-4 hours (CPU)
- **Testing (per model)**: 10-20 min (GPU) / 30-60 min (CPU)
- **Total for 4 models**: 2-4 hours (GPU) / 10-20 hours (CPU)

---

## Expected Insights

After Stage 2, you should be able to answer:

1. **Do models learn spatial blur patterns?**
   - If yes: Large cross-pattern gap
   - If no: Small cross-pattern gap

2. **Which pattern is most informative?**
   - Check which trained model generalizes best to others
   - E.g., if Uniform model works well on all patterns → Uniform is good representation

3. **Asymmetric generalization?**
   - Does Progressive→Reverse work better than Reverse→Progressive?
   - This reveals directional bias in spatial attention

4. **Comparison with Stage 1**:
   - Stage 1: Clear only → fails completely
   - Stage 2: Diverse blur intensity → should work much better
   - **Key**: Intensity diversity >> Pattern diversity

---

## Troubleshooting

### Problem: Models not learning well

Check:
- Validation loss decreasing?
- Using diverse blur intensities (0.0-3.0)?
- Early stopping too aggressive?

### Problem: All models show same performance

Possible causes:
- Models might have learned abstract features (good!)
- Or models all failed equally (bad)
- Check absolute accuracy values

### Problem: Out of memory

Solutions:
```bash
# Reduce batch size or use CPU
python run_stage2_experiment.py --device cpu

# Or train models sequentially instead of all at once
```

---

## Next Steps

After Stage 2, you can:

1. **Compare with Mixed Strategy**:
   - Stage 2 models vs. Original Mixed Model
   - Which approach is better?

2. **Analyze attention patterns**:
   - Visualize where each model looks
   - Do Progressive models have different attention?

3. **Test on new patterns**:
   - Create "middle blur" pattern
   - Test all models on it

---

## Reference

- Training script: `train_single_pattern.py`
- Testing script: `test_mixed_dataset.py`
- Full automation: `run_stage2_experiment.py`
- Dataset: `progressive_degradation.py`
- Mixed test dataset: `test_mixed_dataset.py` (MixedGeneralizationTestDataset)

