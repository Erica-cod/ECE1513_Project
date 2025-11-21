"""
Run complete Stage 1 experiment
1. Train on clear images
2. Test on 4 blur patterns x 16 blur intensities (0.0-3.0, step 0.2)
"""
import subprocess
import sys
import argparse


def run_stage1_experiment(device='cuda', train_size=2000, val_size=400, 
                          num_epochs=40, num_test_samples=500):
    """
    Run complete Stage 1 experiment
    """
    print("=" * 70)
    print("Stage 1 Complete Experiment: Train on Clear + Comprehensive Blur Test")
    print("=" * 70)
    
    print("\nExperiment workflow:")
    print("  Step 1: Train model on clear images")
    print("  Step 2: Test on 4 blur patterns x 16 blur intensities (0.0-3.0, step 0.2)")
    print("=" * 70)
    
    # Step 1: Training
    print("\n" + "=" * 70)
    print("Step 1/2: Train Model (clear images only)")
    print("=" * 70)
    
    train_cmd = [
        sys.executable, 'train_on_clear_only.py',
        '--train_size', str(train_size),
        '--val_size', str(val_size),
        '--num_epochs', str(num_epochs),
        '--device', device
    ]
    
    print(f"Command: {' '.join(train_cmd)}")
    
    result = subprocess.run(train_cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print("[FAILED] Training failed")
        print(result.stderr)
        return False
    
    print(result.stdout)
    
    # Extract model path from output
    output_lines = result.stdout.split('\n')
    model_path = None
    
    for line in output_lines:
        if 'best_model.pth' in line and 'python test_clear_model_comprehensive.py' in line:
            # Extract path
            parts = line.split('--model_path')
            if len(parts) > 1:
                model_path = parts[1].split('--device')[0].strip()
                break
    
    if not model_path:
        # Try to find latest clear_only directory
        import os
        import glob
        results_dirs = glob.glob('results/clear_only_*')
        if results_dirs:
            latest_dir = max(results_dirs, key=os.path.getctime)
            model_path = os.path.join(latest_dir, 'best_model.pth')
        else:
            print("[FAILED] Cannot find trained model")
            return False
    
    print(f"\n[SUCCESS] Training completed")
    print(f"[SUCCESS] Model path: {model_path}")
    
    # Step 2: Testing
    print("\n" + "=" * 70)
    print("Step 2/2: Comprehensive Test (4 patterns x 16 intensities)")
    print("=" * 70)
    
    test_cmd = [
        sys.executable, 'test_clear_model_comprehensive.py',
        '--model_path', model_path,
        '--num_samples', str(num_test_samples),
        '--device', device
    ]
    
    print(f"Command: {' '.join(test_cmd)}")
    
    result = subprocess.run(test_cmd)
    
    if result.returncode != 0:
        print("[FAILED] Testing failed")
        return False
    
    print("\n" + "=" * 70)
    print("[SUCCESS] Stage 1 experiment completed!")
    print("=" * 70)
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Run Stage 1 complete experiment')
    parser.add_argument('--device', type=str, default='cuda', 
                       help='Device to use (cuda/cpu)')
    parser.add_argument('--train_size', type=int, default=2000,
                       help='Training set size')
    parser.add_argument('--val_size', type=int, default=400,
                       help='Validation set size')
    parser.add_argument('--num_epochs', type=int, default=40,
                       help='Number of training epochs')
    parser.add_argument('--num_test_samples', type=int, default=500,
                       help='Number of test samples per condition')
    
    args = parser.parse_args()
    
    success = run_stage1_experiment(
        device=args.device,
        train_size=args.train_size,
        val_size=args.val_size,
        num_epochs=args.num_epochs,
        num_test_samples=args.num_test_samples
    )
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()

