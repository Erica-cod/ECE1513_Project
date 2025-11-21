"""
Run complete Stage 2 experiment:
1. Train 4 models, each on one blur pattern (with diverse blur intensities 0.0-3.0)
2. Test each model on a MIXED dataset containing:
   - All 4 blur patterns mixed
   - All blur intensities (0.0-3.0) mixed
   - Clear images included
3. Generate comparison summary showing which models generalize best
"""
import subprocess
import sys
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt


def run_stage2_experiment(device='cuda', train_size=2000, val_size=400, 
                          num_epochs=40, num_test_samples=500):
    """
    Run complete Stage 2 experiment
    """
    print("=" * 70)
    print("Stage 2 Complete Experiment: Cross-Pattern Generalization")
    print("=" * 70)
    
    print("\nExperimental Design:")
    print("  Train 4 models:")
    print("    - Model 1: Uniform pattern (blur 0.0-3.0)")
    print("    - Model 2: Progressive pattern (blur 0.0-3.0)")
    print("    - Model 3: Reverse Progressive pattern (blur 0.0-3.0)")
    print("    - Model 4: Random pattern (blur 0.0-3.0)")
    print("\n  Test each model on MIXED dataset:")
    print("    - All 4 patterns mixed together")
    print("    - All blur intensities mixed together")
    print("    - Clear images included")
    print("  Goal: Check if models learn pattern or character features")
    print("=" * 70)
    
    patterns = ['uniform', 'progressive', 'reverse_progressive', 'random']
    pattern_names = {
        'uniform': 'Uniform',
        'progressive': 'Progressive',
        'reverse_progressive': 'Reverse Progressive',
        'random': 'Random'
    }
    
    model_paths = {}
    
    # Step 1: Train 4 models
    print("\n" + "=" * 70)
    print("Step 1/2: Train 4 Models (one per blur pattern)")
    print("=" * 70)
    
    for i, pattern in enumerate(patterns, 1):
        print(f"\n{'-'*70}")
        print(f"Training Model {i}/4: {pattern_names[pattern]} pattern")
        print(f"{'-'*70}")
        
        train_cmd = [
            sys.executable, 'train_single_pattern.py',
            '--pattern', pattern,
            '--train_size', str(train_size),
            '--val_size', str(val_size),
            '--num_epochs', str(num_epochs),
            '--device', device
        ]
        
        print(f"Command: {' '.join(train_cmd)}")
        
        result = subprocess.run(train_cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"[FAILED] Training {pattern} failed")
            print(result.stderr)
            return False
        
        print(result.stdout)
        
        # Extract model path
        output_lines = result.stdout.split('\n')
        model_path = None
        
        for line in output_lines:
            if 'Model saved in:' in line:
                model_path = line.split('Model saved in:')[1].strip()
                model_path = os.path.join(model_path, 'best_model.pth')
                break
        
        if not model_path or not os.path.exists(model_path):
            # Try to find latest directory
            import glob
            results_dirs = glob.glob(f'results_stage2/{pattern}_*')
            if results_dirs:
                latest_dir = max(results_dirs, key=os.path.getctime)
                model_path = os.path.join(latest_dir, 'best_model.pth')
        
        if not model_path or not os.path.exists(model_path):
            print(f"[FAILED] Cannot find trained model for {pattern}")
            return False
        
        model_paths[pattern] = model_path
        print(f"\n[SUCCESS] {pattern_names[pattern]} model trained")
        print(f"[SUCCESS] Model path: {model_path}")
    
    # Step 2: Test on mixed dataset
    print("\n" + "=" * 70)
    print("Step 2/2: Test on Mixed Generalization Dataset")
    print("=" * 70)
    print("\nTest dataset contains:")
    print("  - All 4 blur patterns mixed")
    print("  - All blur intensities (0.0-3.0) mixed")
    print("  - Clear images included")
    print("  - Goal: Test true generalization ability")
    
    all_results = {}
    
    for i, pattern in enumerate(patterns, 1):
        print(f"\n{'-'*70}")
        print(f"Testing Model {i}/4: {pattern_names[pattern]} (trained on {pattern})")
        print(f"{'-'*70}")
        
        test_cmd = [
            sys.executable, 'test_mixed_dataset.py',
            '--model_path', model_paths[pattern],
            '--num_samples', str(num_test_samples),
            '--device', device
        ]
        
        print(f"Command: {' '.join(test_cmd)}")
        
        result = subprocess.run(test_cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"[FAILED] Testing {pattern} failed")
            print(result.stderr)
            return False
        
        print(result.stdout)
        
        # Load results
        results_path = os.path.join(os.path.dirname(model_paths[pattern]), 
                                    'mixed_dataset_results.json')
        with open(results_path, 'r', encoding='utf-8') as f:
            all_results[pattern] = json.load(f)
        
        print(f"\n[SUCCESS] {pattern_names[pattern]} model tested on mixed dataset")
    
    # Step 3: Generate comparison summary
    print("\n" + "=" * 70)
    print("Step 3/3: Generate Comparison Summary")
    print("=" * 70)
    
    generate_comparison_summary(all_results, patterns, pattern_names)
    
    print("\n" + "=" * 70)
    print("[SUCCESS] Stage 2 experiment completed!")
    print("=" * 70)
    
    return True


def generate_comparison_summary(all_results, patterns, pattern_names):
    """
    Generate comparison summary for all models tested on mixed dataset
    """
    # Extract overall accuracies
    print("\nOverall Performance on Mixed Dataset:")
    print("-" * 70)
    print(f"{'Training Pattern':<20s} {'Char Acc':<12s} {'Seq Acc':<12s} {'Edit Dist':<12s}")
    print("-" * 70)
    
    accuracies = []
    
    for pattern in patterns:
        metrics = all_results[pattern]['overall_metrics']
        char_acc = metrics['char_accuracy']
        seq_acc = metrics['seq_accuracy']
        edit_dist = metrics['edit_distance']
        
        accuracies.append(char_acc)
        
        print(f"{pattern_names[pattern]:<20s} {char_acc:<12.2%} {seq_acc:<12.2%} {edit_dist:<12.3f}")
    
    print("-" * 70)
    print(f"{'Average':<20s} {np.mean(accuracies):<12.2%}")
    print(f"{'Std Dev':<20s} {np.std(accuracies):<12.2%}")
    
    # Determine best and worst
    best_idx = np.argmax(accuracies)
    worst_idx = np.argmin(accuracies)
    
    print(f"\nBest:  {pattern_names[patterns[best_idx]]} ({accuracies[best_idx]:.2%})")
    print(f"Worst: {pattern_names[patterns[worst_idx]]} ({accuracies[worst_idx]:.2%})")
    print(f"Gap:   {(accuracies[best_idx] - accuracies[worst_idx]):.2%}")
    
    # Check if all models perform similarly
    performance_std = np.std(accuracies)
    if performance_std < 0.05:
        print(f"\n[EXCELLENT] All models perform similarly (std={performance_std:.3f})")
        print(f"Models learned general character features, not pattern-specific features!")
    elif performance_std < 0.10:
        print(f"\n[GOOD] Models have similar performance (std={performance_std:.3f})")
        print(f"Some pattern dependency but generally good generalization")
    else:
        print(f"\n[POOR] Models have very different performance (std={performance_std:.3f})")
        print(f"Models are heavily pattern-dependent")
    
    # Breakdown by pattern and intensity
    print("\n" + "=" * 70)
    print("Breakdown Analysis")
    print("=" * 70)
    
    plot_comparison_breakdown(all_results, patterns, pattern_names)
    
    # Save summary
    output_dir = 'results_stage2'
    os.makedirs(output_dir, exist_ok=True)
    
    summary_path = os.path.join(output_dir, 'comparison_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump({
            'patterns': patterns,
            'pattern_names': pattern_names,
            'overall_results': {
                pattern: all_results[pattern]['overall_metrics']
                for pattern in patterns
            },
            'statistics': {
                'mean_accuracy': float(np.mean(accuracies)),
                'std_accuracy': float(np.std(accuracies)),
                'best_pattern': patterns[best_idx],
                'worst_pattern': patterns[worst_idx],
                'gap': float(accuracies[best_idx] - accuracies[worst_idx])
            }
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n[SAVED] Summary saved: {summary_path}")


def plot_comparison_breakdown(all_results, patterns, pattern_names):
    """Visualize comparison breakdown"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Left plot: Overall accuracy comparison
    ax1 = axes[0]
    
    overall_accs = [all_results[p]['overall_metrics']['char_accuracy'] * 100 
                    for p in patterns]
    colors = ['blue', 'orange', 'green', 'purple']
    
    bars = ax1.bar(range(4), overall_accs, color=colors, alpha=0.7, edgecolor='black')
    
    # Add values on bars
    for bar, acc in zip(bars, overall_accs):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1f}%',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax1.set_xticks(range(4))
    ax1.set_xticklabels([pattern_names[p] for p in patterns], fontsize=11)
    ax1.set_ylabel('Character Accuracy (%)', fontsize=12)
    ax1.set_title('Overall Performance on Mixed Dataset\n(All patterns + intensities mixed)', 
                  fontsize=13, fontweight='bold')
    ax1.set_ylim([0, 100])
    ax1.grid(True, axis='y', alpha=0.3)
    
    # Right plot: Performance by test pattern
    ax2 = axes[1]
    
    test_patterns = ['uniform', 'progressive', 'reverse_progressive', 'random']
    x_pos = np.arange(len(test_patterns))
    width = 0.2
    
    for i, train_pattern in enumerate(patterns):
        pattern_results = all_results[train_pattern]['by_pattern']
        accs = [pattern_results[tp]['accuracy'] * 100 for tp in test_patterns]
        
        ax2.bar(x_pos + i * width, accs, width, label=f'Train: {pattern_names[train_pattern]}',
                color=colors[i], alpha=0.7, edgecolor='black')
    
    ax2.set_xticks(x_pos + width * 1.5)
    ax2.set_xticklabels([pattern_names[p] for p in test_patterns], fontsize=10)
    ax2.set_ylabel('Character Accuracy (%)', fontsize=12)
    ax2.set_title('Performance Breakdown by Test Pattern', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9, loc='best')
    ax2.set_ylim([0, 100])
    ax2.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join('results_stage2', 'comparison_breakdown.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[SAVED] Visualization: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Run Stage 2 complete experiment')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--train_size', type=int, default=2000)
    parser.add_argument('--val_size', type=int, default=400)
    parser.add_argument('--num_epochs', type=int, default=40)
    parser.add_argument('--num_test_samples', type=int, default=500)
    
    args = parser.parse_args()
    
    success = run_stage2_experiment(
        device=args.device,
        train_size=args.train_size,
        val_size=args.val_size,
        num_epochs=args.num_epochs,
        num_test_samples=args.num_test_samples
    )
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()

