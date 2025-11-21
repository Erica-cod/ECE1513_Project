# Project Summary

## Impact of Image Blur Patterns and Intensity on OCR Recognition Accuracy

This project investigates how different blur degradation patterns and blur intensities affect OCR model performance using a CNN-Transformer architecture.

### Four Blur Degradation Methods

1. **Uniform Blur**: Consistent Gaussian blur applied across the entire image
2. **Progressive Blur**: Gradually decreasing blur from left (high blur) to right (clear)
3. **Reverse Progressive Blur**: Gradually increasing blur from left (clear) to right (high blur)
4. **Random Segmented Blur**: Random blur intensities applied to different image segments

### Three-Stage Experimental Approach

**Stage 1: Inflection Point Analysis**
We evaluated the accuracy-blur intensity curve using a mixed-strategy trained model across seven blur levels (0.0 to 3.0). Results showed accuracy declining from 79.16% (clear) to 59.61% (extreme blur), with a critical inflection point occurring between blur strengths 2.0-2.5, where performance degradation accelerates significantly.

**Stage 2: Cross-Pattern Dependency Testing**
We conducted cross-testing to examine whether models develop dependency on specific blur spatial distributions. The mixed-strategy model, trained exclusively on uniform blur patterns, was tested against unseen non-uniform patterns (progressive, reverse progressive, random). Remarkably, the model showed minimal performance degradation (-2.54% average change), and even slight improvements in some cases, demonstrating that it learned abstract character features rather than overfitting to uniform blur patterns.

**Stage 3: Improving OCR Robustness**
Based on experimental findings, we propose several strategies to enhance OCR accuracy on degraded images:

1. **Mixed-Strategy Training**: Training with diverse blur levels (discrete levels: 0.0, 0.2, 0.4, 0.6, 0.8, 1.0) significantly improves generalization compared to single-strategy training. Single-strategy models exhibited severe overfitting (6% accuracy), while mixed-strategy models achieved 73-79% accuracy.

2. **Data Augmentation**: Incorporating various degradation patterns during training prevents spurious correlation with specific blur characteristics.

3. **Architecture Considerations**: The auto-regressive nature of Transformer decoders can lead to error accumulation. Future work could explore bidirectional attention mechanisms or error correction modules.

4. **Adaptive Preprocessing**: Blur detection and adaptive preprocessing based on local blur intensity could improve performance on heterogeneously degraded images.

### Key Findings

- **Blur intensity matters more than blur pattern**: The mixed-strategy model generalized well across different spatial blur distributions, suggesting that blur intensity is the primary factor affecting recognition accuracy.

- **Critical threshold exists**: Performance degradation accelerates beyond blur strength 2.0-2.5, indicating a perceptual threshold where character features become irrecoverable.

- **Training strategy is crucial**: Mixed-strategy training with diverse blur levels is essential for building robust OCR models that can handle real-world degraded images.

### Experimental Results Summary

| Model Type | Training Strategy | Clear Accuracy | Heavy Blur (2.0) | Pattern Generalization |
|------------|------------------|----------------|------------------|----------------------|
| Mixed Model | Diverse blur levels | 79.16% | 70.14% | ✓ Excellent (-2.54% avg) |
| Single-Strategy | Uniform only | 6% | 6% | ✗ Poor (severe overfitting) |
| Robust Model | Custom continuous blur | 0.43% | 0.43% | ✗ Failed (implementation mismatch) |

### Conclusion

This study demonstrates that OCR model robustness to blur degradation depends critically on training strategy diversity rather than architectural complexity. The mixed-strategy approach successfully learns generalizable character features that transfer across different blur spatial distributions, making it suitable for real-world applications with unpredictable image quality.

