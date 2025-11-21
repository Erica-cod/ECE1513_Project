"""
Stage 1 Experiment: Train on clear images only
Then test on 4 blur patterns x 16 blur intensities (0.0-3.0, step 0.2)
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import json
from datetime import datetime
import argparse

from progressive_degradation import ProgressiveDegradationDataset
from model import OCRModel, count_parameters
from train import train_epoch, validate


def train_on_clear_images(train_size=2000, val_size=400, num_epochs=40, 
                          batch_size=32, learning_rate=0.0003, device='cuda'):
    """
    Train model on clear images only
    
    Args:
        train_size: Training set size
        val_size: Validation set size
        num_epochs: Number of epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: Device (cuda/cpu)
    """
    print("=" * 60)
    print("Stage 1: Train on Clear Images")
    print("=" * 60)
    print("\nExperimental Design:")
    print("  Training: Clear images only (blur = 0.0)")
    print("  Testing: 4 blur patterns x 16 blur intensities (0.0-3.0, step 0.2)")
    print("=" * 60)
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join('results', f'clear_only_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nOutput directory: {output_dir}")
    
    # Save configuration
    config = {
        'experiment': 'stage_1_clear_only',
        'train_size': train_size,
        'val_size': val_size,
        'num_epochs': num_epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'train_blur': 0.0,
        'description': 'Train on clear images, test on 4 patterns x 7 blur levels'
    }
    
    with open(os.path.join(output_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    # Create datasets - clear images only
    print("\nCreating datasets...")
    train_dataset = ProgressiveDegradationDataset(
        num_samples=train_size,
        degradation_strategy='specific',
        specific_level='level_0',  # blur = 0.0
        split='train'
    )
    
    val_dataset = ProgressiveDegradationDataset(
        num_samples=val_size,
        degradation_strategy='specific',
        specific_level='level_0',  # blur = 0.0
        split='val'
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    
    vocab_size = train_dataset.vocab_size
    
    print(f"Training samples: {train_size} (all clear)")
    print(f"Validation samples: {val_size} (all clear)")
    print(f"Vocabulary size: {vocab_size}")
    
    # Create model
    print("\nCreating model...")
    device_obj = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device_obj}")
    
    model = OCRModel(
        vocab_size=vocab_size,
        d_model=256,
        nhead=4,
        num_layers=3,
        dim_feedforward=512,
        dropout=0.1
    ).to(device_obj)
    
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Training configuration
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Training loop
    print("\nStarting training...")
    print(f"Epochs: {num_epochs}")
    print(f"Learning rate: {learning_rate}")
    print(f"Batch size: {batch_size}")
    print("=" * 60)
    
    best_val_loss = float('inf')
    early_stop_patience = 20
    early_stop_counter = 0
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'learning_rates': []
    }
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Train
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device_obj,
            use_forgetting=False
        )
        
        # Validate
        val_loss = validate(
            model, val_loader, criterion, device_obj,
            use_forgetting=False
        )
        
        # Update learning rate
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Record history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['learning_rates'].append(current_lr)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Learning Rate: {current_lr:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config
            }
            
            torch.save(
                checkpoint,
                os.path.join(output_dir, 'best_model.pth')
            )
            print(f"[SAVED] Best model (val_loss: {val_loss:.4f})")
        else:
            early_stop_counter += 1
            print(f"[WARNING] Val loss not improved ({early_stop_counter}/{early_stop_patience})")
        
        # Early stopping
        if early_stop_counter >= early_stop_patience:
            print(f"\nEarly stopping triggered (patience={early_stop_patience})")
            break
    
    # Save training history
    with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Model saved in: {output_dir}")
    print("=" * 60)
    
    return output_dir


def main():
    parser = argparse.ArgumentParser(description='Stage 1: Train on clear images only')
    parser.add_argument('--train_size', type=int, default=2000)
    parser.add_argument('--val_size', type=int, default=400)
    parser.add_argument('--num_epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--learning_rate', type=float, default=0.0003)
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    output_dir = train_on_clear_images(
        train_size=args.train_size,
        val_size=args.val_size,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device
    )
    
    print(f"\nNext, run testing:")
    print(f"python test_clear_model_comprehensive.py --model_path {output_dir}/best_model.pth --device {args.device}")


if __name__ == '__main__':
    main()

