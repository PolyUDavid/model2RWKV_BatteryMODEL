"""
Battery RWKV Training Script - With Real-time Terminal Output
==============================================================

Model 2: Battery Management System
Architecture: RWKV (Receptance Weighted Key Value)

Features:
- Real-time training progress in terminal
- Live metrics display (Loss, R², MAE)
- 3-stage learning rate schedule
- Early stopping
- Multi-task loss balancing

Author: NOK KO
Date: 2026-01-28
Version: 1.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import json
import numpy as np
from pathlib import Path
import sys
import time
from datetime import datetime

# Add models path
sys.path.append(str(Path(__file__).parent.parent / 'models'))
from rwkv_battery import BatteryRWKV


class BatteryDataset(Dataset):
    """Battery dataset with normalization"""
    
    def __init__(self, json_path: str, feature_stats=None):
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # Extract features (11 features)
        features = torch.tensor([
            [
                sample['soc_current_percent'],
                sample['battery_temp_current_celsius'],
                sample['current_ampere'],
                sample['voltage_volt'],
                sample['ambient_temp_celsius'],
                sample['cycle_count'],
                sample['soh_current_percent'],
                sample['power_kw'],
                sample['time_step_seconds'],
                sample['drive_mode'],
                sample['weather_condition']
            ]
            for sample in data
        ], dtype=torch.float32)
        
        # Extract targets (5 targets)
        targets = torch.tensor([
            [
                sample['soc_next_percent'],
                sample['battery_temp_next_celsius'],
                sample['soh_next_percent'],
                sample['remaining_capacity_kwh'],
                sample['voltage_next_volt']
            ]
            for sample in data
        ], dtype=torch.float32)
        
        # Feature normalization
        if feature_stats is None:
            self.feature_mean = features.mean(dim=0)
            self.feature_std = features.std(dim=0) + 1e-8
        else:
            self.feature_mean = feature_stats['mean']
            self.feature_std = feature_stats['std']
        
        self.features = (features - self.feature_mean) / self.feature_std
        
        # Target scaling (scale down for better training)
        self.targets = targets.clone()
        self.targets[:, 0] /= 100.0  # SOC: 0-100 → 0-1
        self.targets[:, 1] /= 100.0  # Temp: 0-70 → 0-0.7
        self.targets[:, 2] /= 100.0  # SOH: 60-100 → 0.6-1.0
        self.targets[:, 3] /= 100.0  # Capacity: 0-75 → 0-0.75
        self.targets[:, 4] /= 500.0  # Voltage: 250-450 → 0.5-0.9
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]
    
    def get_feature_stats(self):
        return {'mean': self.feature_mean, 'std': self.feature_std}


def compute_metrics(predictions, targets):
    """
    Compute R² and MAE for each target
    
    Targets:
      0: SOC (scaled 0-1)
      1: Temperature (scaled 0-0.7)
      2: SOH (scaled 0.6-1.0)
      3: Capacity (scaled 0-0.75)
      4: Voltage (scaled 0.5-0.9)
    """
    predictions = predictions.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()
    
    metrics = {}
    target_names = ['SOC', 'Temp', 'SOH', 'Capacity', 'Voltage']
    scales = [100.0, 100.0, 100.0, 100.0, 500.0]  # Rescale for metrics
    
    for i, (name, scale) in enumerate(zip(target_names, scales)):
        pred = predictions[:, i] * scale
        true = targets[:, i] * scale
        
        # R²
        ss_res = np.sum((true - pred) ** 2)
        ss_tot = np.sum((true - np.mean(true)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        # MAE
        mae = np.mean(np.abs(true - pred))
        
        metrics[f'r2_{name.lower()}'] = r2
        metrics[f'mae_{name.lower()}'] = mae
    
    # Overall metrics
    metrics['r2_overall'] = np.mean([metrics[f'r2_{name.lower()}'] for name in target_names])
    metrics['mae_overall'] = np.mean([metrics[f'mae_{name.lower()}'] for name in target_names])
    
    return metrics


def multi_task_loss(predictions, targets):
    """
    Multi-task loss with balanced weighting
    
    Physics constraints:
    - SOC must be 0-100%
    - SOH must be 60-100%
    - Temperature must be positive
    - Capacity must be non-negative
    """
    # MSE loss per task
    loss_soc = F.mse_loss(predictions[:, 0], targets[:, 0])
    loss_temp = F.mse_loss(predictions[:, 1], targets[:, 1])
    loss_soh = F.mse_loss(predictions[:, 2], targets[:, 2])
    loss_capacity = F.mse_loss(predictions[:, 3], targets[:, 3])
    loss_voltage = F.mse_loss(predictions[:, 4], targets[:, 4])
    
    # Balanced weighting (all tasks equal importance)
    total_loss = (loss_soc + loss_temp + loss_soh + loss_capacity + loss_voltage) / 5.0
    
    # Physics penalty (soft constraints)
    penalty = 0.0
    
    # SOC should be in [0, 1] (scaled)
    penalty += torch.sum(F.relu(-predictions[:, 0])) * 0.01  # negative penalty
    penalty += torch.sum(F.relu(predictions[:, 0] - 1.0)) * 0.01  # >100% penalty
    
    # SOH should be >= 0.6 (60%)
    penalty += torch.sum(F.relu(0.6 - predictions[:, 2])) * 0.01
    
    # Temperature should be non-negative
    penalty += torch.sum(F.relu(-predictions[:, 1])) * 0.01
    
    return total_loss + penalty


def get_lr_schedule(epoch, total_epochs=150):
    """
    3-stage learning rate schedule
    
    Stage 1 (0-10): Warmup
    Stage 2 (10-100): Stable
    Stage 3 (100-150): Cosine decay
    """
    warmup_epochs = 10
    stable_epochs = 90
    
    base_lr = 1e-4
    min_lr = 1e-6
    
    if epoch < warmup_epochs:
        # Linear warmup
        return base_lr * (epoch + 1) / warmup_epochs
    elif epoch < warmup_epochs + stable_epochs:
        # Stable
        return base_lr
    else:
        # Cosine decay
        progress = (epoch - warmup_epochs - stable_epochs) / (total_epochs - warmup_epochs - stable_epochs)
        return min_lr + (base_lr - min_lr) * 0.5 * (1 + np.cos(np.pi * progress))


def print_progress_bar(current, total, metrics, prefix='', length=40):
    """Print progress bar with metrics in terminal"""
    percent = current / total
    filled = int(length * percent)
    bar = '█' * filled + '░' * (length - filled)
    
    metrics_str = ' | '.join([f"{k}: {v:.4f}" for k, v in metrics.items()])
    
    print(f'\r{prefix} [{bar}] {percent*100:.1f}% | {metrics_str}', end='', flush=True)


def train_model():
    """Main training loop with real-time terminal output"""
    
    print("\n" + "=" * 80)
    print("Battery RWKV Training - Model 2")
    print("=" * 80)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    
    # Load data
    print("\n📂 Loading data...")
    data_path = Path(__file__).parent.parent / 'training_data' / 'battery_training_data.json'
    
    full_dataset = BatteryDataset(str(data_path))
    feature_stats = full_dataset.get_feature_stats()
    
    # Split dataset
    total_size = len(full_dataset)
    train_size = 21000
    val_size = 4500
    test_size = 4500
    
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, 
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"   ✓ Train: {len(train_dataset)} samples")
    print(f"   ✓ Val:   {len(val_dataset)} samples")
    print(f"   ✓ Test:  {len(test_dataset)} samples")
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)
    
    # Model
    print("\n🧠 Creating model...")
    model = BatteryRWKV(
        input_dim=11,
        hidden_dim=256,
        num_layers=6,
        ffn_dim=1024,
        output_dim=5,
        dropout=0.1
    ).to(device)
    
    print(f"   ✓ Parameters: {model.get_num_params():,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    
    # Training config
    num_epochs = 150
    patience = 25
    best_val_r2 = -float('inf')
    patience_counter = 0
    
    # Training history
    history = {
        'epochs': [],
        'train_loss': [],
        'val_loss': [],
        'val_r2': [],
        'val_mae': [],
        'lr': []
    }
    
    print("\n" + "=" * 80)
    print("🚀 Starting Training")
    print("=" * 80)
    
    start_time = time.time()
    
    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        
        # Update learning rate
        lr = get_lr_schedule(epoch - 1, num_epochs)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Determine stage
        if epoch <= 10:
            stage = "WARMUP"
        elif epoch <= 100:
            stage = "STABLE"
        else:
            stage = "DECAY"
        
        # ===== TRAINING =====
        model.train()
        train_losses = []
        
        print(f"\n📊 Epoch {epoch}/{num_epochs} [{stage}] | LR: {lr:.2e}")
        print("-" * 80)
        
        for batch_idx, (features, targets) in enumerate(train_loader):
            features, targets = features.to(device), targets.to(device)
            
            # Forward pass
            predictions = model(features)
            loss = multi_task_loss(predictions, targets)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_losses.append(loss.item())
            
            # Real-time progress
            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(train_loader):
                avg_loss = np.mean(train_losses[-50:])
                metrics = {'Loss': avg_loss}
                print_progress_bar(
                    batch_idx + 1, 
                    len(train_loader), 
                    metrics,
                    prefix=f"  Training  ",
                    length=50
                )
        
        print()  # New line after progress bar
        
        epoch_train_loss = np.mean(train_losses)
        
        # ===== VALIDATION =====
        model.eval()
        val_losses = []
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_idx, (features, targets) in enumerate(val_loader):
                features, targets = features.to(device), targets.to(device)
                
                predictions = model(features)
                loss = multi_task_loss(predictions, targets)
                
                val_losses.append(loss.item())
                all_predictions.append(predictions)
                all_targets.append(targets)
                
                # Real-time progress
                if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(val_loader):
                    avg_loss = np.mean(val_losses)
                    metrics = {'Loss': avg_loss}
                    print_progress_bar(
                        batch_idx + 1,
                        len(val_loader),
                        metrics,
                        prefix=f"  Validation",
                        length=50
                    )
        
        print()  # New line
        
        # Compute metrics
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        val_metrics = compute_metrics(all_predictions, all_targets)
        epoch_val_loss = np.mean(val_losses)
        
        # Print epoch summary
        print("\n  📈 Epoch Summary:")
        print(f"     Train Loss: {epoch_train_loss:.6f}")
        print(f"     Val Loss:   {epoch_val_loss:.6f}")
        print(f"     Val R²:     {val_metrics['r2_overall']:.4f} (SOC: {val_metrics['r2_soc']:.4f}, Temp: {val_metrics['r2_temp']:.4f}, SOH: {val_metrics['r2_soh']:.4f})")
        print(f"     Val MAE:    {val_metrics['mae_overall']:.4f} (SOC: {val_metrics['mae_soc']:.2f}%, Temp: {val_metrics['mae_temp']:.2f}°C)")
        
        epoch_time = time.time() - epoch_start
        print(f"     Time:       {epoch_time:.1f}s")
        
        # Save history
        history['epochs'].append(epoch)
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['val_r2'].append(val_metrics['r2_overall'])
        history['val_mae'].append(val_metrics['mae_overall'])
        history['lr'].append(lr)
        
        # Check for best model
        if val_metrics['r2_overall'] > best_val_r2:
            best_val_r2 = val_metrics['r2_overall']
            patience_counter = 0
            
            # Save checkpoint
            checkpoint = {
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'r2': val_metrics['r2_overall'],
                'mae': val_metrics['mae_overall'],
                'val_metrics': val_metrics,
                'feature_stats': feature_stats
            }
            
            checkpoint_path = Path(__file__).parent / 'best_battery.pth'
            torch.save(checkpoint, checkpoint_path)
            
            print(f"     ⭐ NEW BEST! R² = {best_val_r2:.4f} (saved)")
        else:
            patience_counter += 1
            print(f"     Patience: {patience_counter}/{patience}")
        
        # Early stopping
        if patience_counter >= patience:
            print(f"\n⚠️  Early stopping at epoch {epoch} (patience {patience} reached)")
            break
    
    total_time = time.time() - start_time
    
    print("\n" + "=" * 80)
    print("✅ Training Complete!")
    print("=" * 80)
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Best Val R²: {best_val_r2:.4f}")
    
    # Save training history
    history_path = Path(__file__).parent / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\n💾 Training history saved to: {history_path}")
    
    # ===== FINAL TEST =====
    print("\n" + "=" * 80)
    print("🧪 Final Test Evaluation")
    print("=" * 80)
    
    # Load best model
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    test_predictions = []
    test_targets = []
    
    with torch.no_grad():
        for features, targets in test_loader:
            features, targets = features.to(device), targets.to(device)
            predictions = model(features)
            test_predictions.append(predictions)
            test_targets.append(targets)
    
    test_predictions = torch.cat(test_predictions, dim=0)
    test_targets = torch.cat(test_targets, dim=0)
    
    test_metrics = compute_metrics(test_predictions, test_targets)
    
    print(f"\n📊 Test Results:")
    print(f"   Overall R²:  {test_metrics['r2_overall']:.4f} {'✅' if test_metrics['r2_overall'] > 0.95 else '⚠️'}")
    print(f"   Overall MAE: {test_metrics['mae_overall']:.4f}")
    print(f"\n   Per-target R²:")
    print(f"     SOC:      {test_metrics['r2_soc']:.4f} (MAE: {test_metrics['mae_soc']:.2f}%)")
    print(f"     Temp:     {test_metrics['r2_temp']:.4f} (MAE: {test_metrics['mae_temp']:.2f}°C)")
    print(f"     SOH:      {test_metrics['r2_soh']:.4f} (MAE: {test_metrics['mae_soh']:.2f}%)")
    print(f"     Capacity: {test_metrics['r2_capacity']:.4f} (MAE: {test_metrics['mae_capacity']:.2f} kWh)")
    print(f"     Voltage:  {test_metrics['r2_voltage']:.4f} (MAE: {test_metrics['mae_voltage']:.2f} V)")
    
    # Target check
    print(f"\n🎯 Target Achievement:")
    print(f"   R² > 0.95:  {'✅ PASS' if test_metrics['r2_overall'] > 0.95 else '❌ FAIL'}")
    print(f"   MAE < 2%:   {'✅ PASS' if test_metrics['mae_soc'] < 2.0 else '❌ FAIL'}")
    
    print("\n" + "=" * 80)
    print("🎉 Model 2 Training Complete!")
    print("=" * 80)
    
    return test_metrics


if __name__ == "__main__":
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Train model
    test_metrics = train_model()
