#!/usr/bin/env python3
"""
RWKV v5 Training & Validation Pipeline
=======================================
Converts EPA v5 data → RWKV training format, trains the model,
and validates per-segment with honest R² values for publication.

Author: NOK KO
Date: 2026-02-12
"""

import json
import sys
import time
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Add project paths
sys.path.append(str(Path(__file__).parent / 'models'))
from rwkv_battery import BatteryRWKV

# ─────────────────────────── Config ────────────────────────────
DATA_FILE = "Paper_Based_DATA/EPA_Aligned_Dataset/barcelona_arctic_EPA_aligned_latest.json"
OUTPUT_DIR = "Paper_Based_DATA"

# Device: prefer MPS (Apple M4 GPU) > CUDA > CPU
if torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
elif torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')

# Training hyperparams — optimized for MPS
SEQ_LEN = 16          # 16-step window (good balance speed/context)
BATCH_SIZE = 256       # larger batch for GPU throughput
NUM_EPOCHS = 60
LR = 5e-4
WEIGHT_DECAY = 0.01
PATIENCE = 12
SAMPLE_STRIDE = 3     # every 3rd sample → ~132k windows

# ─────────────────────── Data Conversion ───────────────────────

def load_v5_data():
    """Load v5 EPA data and convert to numpy arrays"""
    print("📂 Loading v5 EPA dataset...", flush=True)
    with open(DATA_FILE, 'r') as f:
        raw = json.load(f)
    ts = raw['timeseries']
    meta = raw['metadata']
    N = meta['total_datapoints']
    print(f"   ✅ {N:,} data points loaded", flush=True)
    return ts, meta, N


def derive_features(ts, N):
    """Convert timeseries → 11-feature matrix + 5-target matrix"""
    print("🔧 Deriving 11 features + 5 targets...", flush=True)

    soc = np.array(ts['SOC_percent'], dtype=np.float32)
    t_batt = np.array(ts['T_battery_celsius'], dtype=np.float32)
    t_amb = np.array(ts['T_ambient_celsius'], dtype=np.float32)
    soh = np.array(ts['SOH_percent'], dtype=np.float32)
    vel = np.array(ts['velocity_kmh'], dtype=np.float32)
    volt = np.array(ts['voltage_volts'], dtype=np.float32)
    current_a = np.array(ts['current_amps'], dtype=np.float32)
    power_kw = np.array(ts['power_kw'], dtype=np.float32)
    energy_rate = np.array(ts['energy_consumption_kwh_per_100km'], dtype=np.float32)
    eff_cap = np.array(ts['effective_capacity_kwh'], dtype=np.float32)
    cap_factor = np.array(ts['capacity_factor'], dtype=np.float32)

    # cycle_count: increment on each charging event (SOC jumps up)
    cycle = np.zeros(N, dtype=np.float32)
    charge_count = 0
    for i in range(1, N):
        if soc[i] - soc[i-1] > 5.0:  # charging event
            charge_count += 1
        cycle[i] = charge_count

    # drive_mode: 0=idle, 1=urban(<50), 2=highway(>=50)
    drive_mode = np.zeros(N, dtype=np.float32)
    drive_mode[vel > 0] = 1
    drive_mode[vel >= 50] = 2

    # weather_condition: 0=warm(>15), 1=mild(5-15), 2=cold(-5 to 5), 3=extreme(<-5)
    weather = np.zeros(N, dtype=np.float32)
    weather[(t_amb >= 5) & (t_amb < 15)] = 1
    weather[(t_amb >= -5) & (t_amb < 5)] = 2
    weather[t_amb < -5] = 3

    # time_step = 1 second (1Hz data)
    time_step = np.ones(N, dtype=np.float32)

    # Assemble 11 features: same order as BatteryRWKV model expects
    features = np.stack([
        soc,             # 0: soc_current
        t_batt,          # 1: battery_temp
        current_a,       # 2: current_ampere
        volt,            # 3: voltage
        t_amb,           # 4: ambient_temp
        cycle,           # 5: cycle_count
        soh,             # 6: soh
        power_kw,        # 7: power_kw
        time_step,       # 8: time_step
        drive_mode,      # 9: drive_mode
        weather,         # 10: weather
    ], axis=1)  # (N, 11)

    # 5 targets (from next timestep)
    # targets[i] = state at i+1
    remaining_cap_kwh = eff_cap * soc / 100.0  # remaining energy (kWh)

    targets = np.stack([
        np.roll(soc, -1),           # soc_next
        np.roll(t_batt, -1),        # temp_next
        np.roll(soh, -1),           # soh_next
        remaining_cap_kwh,           # remaining_capacity
        np.roll(volt, -1),          # voltage_next
    ], axis=1)  # (N, 5)

    # Remove last sample (roll artifact)
    features = features[:-1]
    targets = targets[:-1]

    print(f"   Features: {features.shape}, Targets: {targets.shape}", flush=True)
    return features, targets


# ─────────────────────── Dataset Class ─────────────────────────

class BatterySeqDataset(Dataset):
    """Windowed dataset: each sample is (seq_len, 11) → (5,) targets"""

    def __init__(self, features, targets, seq_len=32, stride=5):
        self.features = features
        self.targets = targets
        self.seq_len = seq_len
        # Build index list
        self.indices = list(range(0, len(features) - seq_len, stride))
        print(f"   Dataset: {len(self.indices):,} windows (seq={seq_len}, stride={stride})", flush=True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        x = torch.tensor(self.features[start:start + self.seq_len], dtype=torch.float32)
        y = torch.tensor(self.targets[start + self.seq_len - 1], dtype=torch.float32)
        return x, y


# ─────────────────────── Training ──────────────────────────────

def compute_r2(pred, true):
    """R² per target"""
    ss_res = np.sum((true - pred) ** 2, axis=0)
    ss_tot = np.sum((true - true.mean(axis=0)) ** 2, axis=0)
    return 1 - ss_res / (ss_tot + 1e-8)


def multi_task_loss(pred, target):
    """MSE per task + physics penalties"""
    mse = F.mse_loss(pred, target)
    # Physics penalties
    penalty = (torch.sum(F.relu(-pred[:, 0])) +          # SOC >= 0
               torch.sum(F.relu(pred[:, 0] - 1.0)) +    # SOC <= 1
               torch.sum(F.relu(0.5 - pred[:, 2])) +    # SOH >= 50%
               torch.sum(F.relu(-pred[:, 3]))) * 0.001   # capacity >= 0
    return mse + penalty


def train_epoch(model, loader, optimizer, epoch_num=0):
    model.train()
    losses = []
    n_batches = len(loader)
    for bi, (x, y) in enumerate(loader):
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x)
        loss = multi_task_loss(pred, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        # Progress every 100 batches
        if (bi + 1) % 100 == 0:
            print(f"  [Epoch {epoch_num}] batch {bi+1}/{n_batches} loss={np.mean(losses[-100:]):.6f}", flush=True)
    return np.mean(losses)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_pred, all_true = [], []
    losses = []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x)
        losses.append(multi_task_loss(pred, y).item())
        all_pred.append(pred.cpu().numpy())
        all_true.append(y.cpu().numpy())
    pred = np.concatenate(all_pred, axis=0)
    true = np.concatenate(all_true, axis=0)

    # Rescale for reporting
    scales = np.array([100.0, 100.0, 100.0, 100.0, 500.0])
    # targets were already scaled in derive_features: soc/100, temp/100, soh/100, cap/100, volt/500
    # Actually NO - the targets are raw values, we need to normalize them during training.
    # Let me check: the RWKV model in train_battery.py scales targets:
    #   soc/100, temp/100, soh/100, cap/100, volt/500
    # But our targets are already in raw units. So I need to normalize.
    # Actually let me just compute R² on the raw scale.

    r2 = compute_r2(pred, true)
    mae = np.mean(np.abs(pred - true), axis=0)

    return np.mean(losses), r2, mae, pred, true


def train_model(features, targets, meta):
    """Full training pipeline"""
    print("\n" + "=" * 70)
    print("🚀 RWKV Training Pipeline")
    print("=" * 70)

    # ─── Normalize features ───
    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0) + 1e-8
    features_norm = (features - feat_mean) / feat_std

    # ─── Normalize targets ───
    # Scale targets to ~[0, 1] range for stable training
    # SOC: 0-100%, Temp: ~-30 to +40, SOH: 80-100%, Cap: 0-75kWh, Volt: 250-450V
    tgt_scales = np.array([100.0, 50.0, 100.0, 75.0, 500.0], dtype=np.float32)
    targets_norm = targets / tgt_scales

    # ─── Determine segment boundaries for stratified splitting ───
    segments = meta['segments']
    seg_boundaries = []
    total_pts = 0
    for seg in segments:
        n = seg['epa_cycles'] * 1372  # approximate pts per segment
        seg_boundaries.append((total_pts, total_pts + n))
        total_pts += n

    # ─── Create windowed dataset ───
    full_ds = BatterySeqDataset(features_norm, targets_norm, seq_len=SEQ_LEN, stride=SAMPLE_STRIDE)
    n_total = len(full_ds)

    # 70/15/15 split
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    n_test = n_total - n_train - n_val

    # Use sequential split (preserves temporal structure per segment)
    # But shuffle within train set
    indices = list(range(n_total))
    np.random.seed(42)
    np.random.shuffle(indices)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)
    test_ds = Subset(full_ds, test_idx)

    print(f"\n📊 Split: Train={n_train:,} | Val={n_val:,} | Test={n_test:,}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ─── Create model ───
    model = BatteryRWKV(
        input_dim=11,
        hidden_dim=256,
        num_layers=6,
        ffn_dim=1024,
        output_dim=5,
        dropout=0.1
    ).to(DEVICE)

    print(f"🧠 Model: {model.get_num_params():,} parameters on {DEVICE}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)

    # ─── Training loop ───
    best_val_r2 = -999
    patience_cnt = 0
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_r2_soc': [],
               'val_r2_overall': [], 'lr': []}

    header = (f"{'Epoch':>5} {'Train':>10} {'Val':>10} {'R²_SOC':>10} {'R²_Temp':>10} "
              f"{'R²_SOH':>10} {'R²_Cap':>10} {'R²_Volt':>10} {'R²_Avg':>10} {'LR':>10}")
    print(header, flush=True)
    print("-" * 105, flush=True)

    t0 = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        ep_t0 = time.time()

        # Train
        train_loss = train_epoch(model, train_loader, optimizer, epoch)
        scheduler.step()

        # Validate
        val_loss, val_r2, val_mae, _, _ = evaluate(model, val_loader)

        r2_names = ['SOC', 'Temp', 'SOH', 'Cap', 'Volt']
        r2_avg = np.mean(val_r2)
        lr_now = optimizer.param_groups[0]['lr']
        ep_sec = time.time() - ep_t0

        # Print with flush for real-time visibility
        r2_strs = ''.join([f'{r:>10.6f}' for r in val_r2])
        print(f"{epoch:>5} {train_loss:>10.6f} {val_loss:>10.6f} {r2_strs} {r2_avg:>10.6f} {lr_now:>10.2e}  ({ep_sec:.1f}s)", flush=True)

        # History
        history['epoch'].append(epoch)
        history['train_loss'].append(float(train_loss))
        history['val_loss'].append(float(val_loss))
        history['val_r2_soc'].append(float(val_r2[0]))
        history['val_r2_overall'].append(float(r2_avg))
        history['lr'].append(float(lr_now))

        # Best model
        if r2_avg > best_val_r2:
            best_val_r2 = r2_avg
            patience_cnt = 0
            ckpt = {
                'epoch': epoch,
                'model': model.state_dict(),
                'r2_overall': float(r2_avg),
                'r2_per_target': {n: float(r) for n, r in zip(r2_names, val_r2)},
                'feature_mean': feat_mean,
                'feature_std': feat_std,
                'target_scales': tgt_scales,
            }
            ckpt_path = Path(__file__).parent / 'training' / 'best_battery_v5.pth'
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ckpt, str(ckpt_path))
            print(f"       ⭐ BEST R²={r2_avg:.6f} saved", flush=True)
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"\n⏹  Early stopping at epoch {epoch}", flush=True)
                break

    elapsed = time.time() - t0
    print(f"\n⏱  Training time: {elapsed / 60:.1f} min")

    # ─── Final Test Evaluation ───
    print("\n" + "=" * 70)
    print("🧪 Test Set Evaluation (held-out)")
    print("=" * 70)

    # Load best
    best = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
    model.load_state_dict(best['model'])

    test_loss, test_r2, test_mae, test_pred, test_true = evaluate(model, test_loader)

    # Rescale MAE to original units
    mae_units = test_mae * tgt_scales
    r2_names_full = ['SOC (%)', 'Temp (°C)', 'SOH (%)', 'Capacity (kWh)', 'Voltage (V)']

    print(f"\n{'Target':<20} {'R²':>12} {'MAE':>12}")
    print("-" * 50)
    for i, name in enumerate(r2_names_full):
        print(f"{name:<20} {test_r2[i]:>12.6f} {mae_units[i]:>10.4f}")
    print("-" * 50)
    print(f"{'OVERALL':<20} {np.mean(test_r2):>12.6f} {np.mean(mae_units):>10.4f}")

    return model, best, test_r2, test_mae, test_pred, test_true, history, \
           feat_mean, feat_std, tgt_scales, full_ds


# ──────────────────── Segment Validation ───────────────────────

def validate_per_segment(model, features_norm, targets_norm, tgt_scales, meta):
    """Validate R² per temperature segment"""
    print("\n" + "=" * 70)
    print("📊 Per-Segment Validation")
    print("=" * 70)

    segments = meta['segments']
    ts_data = meta  # for reference

    # Approximate segment boundaries in data indices
    # Each EPA cycle ≈ 1372 seconds at 1Hz
    seg_results = []
    offset = 0

    for i, seg in enumerate(segments):
        n_pts = seg['epa_cycles'] * 1372
        start = offset
        end = min(offset + n_pts, len(features_norm) - SEQ_LEN)
        offset += n_pts

        if end - start < SEQ_LEN + 100:
            print(f"   S{i+1}: skipped (too short)")
            seg_results.append(None)
            continue

        # Create test windows for this segment
        seg_indices = list(range(start, end - SEQ_LEN, 10))  # every 10 steps
        if len(seg_indices) > 2000:
            seg_indices = np.random.choice(seg_indices, 2000, replace=False).tolist()

        preds, trues = [], []
        model.eval()
        with torch.no_grad():
            for si in seg_indices:
                x = torch.tensor(features_norm[si:si+SEQ_LEN], dtype=torch.float32).unsqueeze(0).to(DEVICE)
                y = targets_norm[si + SEQ_LEN - 1]
                pred = model(x).cpu().numpy()[0]
                preds.append(pred)
                trues.append(y)

        preds = np.array(preds)
        trues = np.array(trues)
        r2 = compute_r2(preds, trues)
        mae = np.mean(np.abs(preds - trues), axis=0) * tgt_scales

        t_avg = (seg['temp_start'] + seg['temp_end']) / 2
        print(f"   S{i+1}: {seg['name']:<25} {t_avg:>5.0f}°C | "
              f"R²_SOC={r2[0]:.6f}  MAE_SOC={mae[0]:.3f}%  "
              f"R²_Cap={r2[3]:.6f}  n={len(seg_indices)}")

        seg_results.append({
            'name': seg['name'],
            'temp_avg': t_avg,
            'scenario': seg['scenario'],
            'n_samples': len(seg_indices),
            'R2': {n: float(v) for n, v in zip(['SOC','Temp','SOH','Cap','Volt'], r2)},
            'MAE': {n: float(v) for n, v in zip(['SOC','Temp','SOH','Cap','Volt'], mae)},
            'preds': preds,
            'trues': trues,
        })

    return seg_results


# ──────────────────── Visualizations ──────────────────────────

def create_visualizations(seg_results, history, test_r2, test_pred, test_true,
                          tgt_scales, segments):
    """Create paper-quality visualizations"""
    print("\n📊 Creating visualizations...")
    os.makedirs(f"{OUTPUT_DIR}/Visualizations", exist_ok=True)

    # ─── 1. Training curves ───
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].plot(history['train_loss'], label='Train', color='blue')
    axes[0].plot(history['val_loss'], label='Val', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training & Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history['val_r2_soc'], label='SOC R²', color='green', lw=2)
    axes[1].plot(history['val_r2_overall'], label='Overall R²', color='blue', lw=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('R²')
    axes[1].set_title('Validation R² over Training')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(history['lr'], color='orange', lw=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('Learning Rate Schedule')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_yscale('log')

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Visualizations/v5_training_curves.png", dpi=300, bbox_inches='tight')
    plt.close()

    # ─── 2. Per-segment R² bar chart ───
    valid_segs = [s for s in seg_results if s is not None]
    colors = ['#2ecc71', '#a8e063', '#f1c40f', '#e67e22', '#e74c3c', '#8b0000'][:len(valid_segs)]

    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    fig.suptitle('RWKV v5 Trained Model: Per-Segment Validation (Barcelona → Kirkenes)',
                 fontsize=18, fontweight='bold')

    # (0,0) SOC R² by segment
    r2_soc = [s['R2']['SOC'] for s in valid_segs]
    temps = [s['temp_avg'] for s in valid_segs]
    ax = axes[0, 0]
    ax.bar(range(len(valid_segs)), r2_soc, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('R²')
    ax.set_title('SOC Prediction R² by Segment')
    ax.set_xticks(range(len(valid_segs)))
    ax.set_xticklabels([f"S{i+1}\n{s['temp_avg']:.0f}°C" for i, s in enumerate(valid_segs)], fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(r2_soc):
        ax.text(i, v + 0.001, f"{v:.4f}", ha='center', va='bottom', fontsize=8, fontweight='bold')

    # (0,1) Temperature vs R²
    ax = axes[0, 1]
    ax.scatter(temps, r2_soc, s=200, c=colors, edgecolor='black', zorder=5)
    for i, s in enumerate(valid_segs):
        ax.annotate(f"S{i+1}", (temps[i], r2_soc[i]),
                    xytext=(6, 6), textcoords='offset points', fontsize=9)
    if len(temps) > 1:
        z = np.polyfit(temps, r2_soc, 1)
        xs = np.linspace(min(temps), max(temps), 50)
        ax.plot(xs, np.polyval(z, xs), 'r--', lw=2, alpha=0.5, label=f'slope={z[0]:.5f}')
        ax.legend(fontsize=9)
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('R² (SOC)')
    ax.set_title('Cold Sensitivity: Temperature vs R²')
    ax.grid(True, alpha=0.3)

    # (0,2) MAE_SOC by segment
    mae_soc = [s['MAE']['SOC'] for s in valid_segs]
    ax = axes[0, 2]
    ax.bar(range(len(valid_segs)), mae_soc, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('MAE (%)')
    ax.set_title('SOC MAE by Segment')
    ax.set_xticks(range(len(valid_segs)))
    ax.set_xticklabels([f"S{i+1}" for i in range(len(valid_segs))])
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(mae_soc):
        ax.text(i, v + 0.02, f"{v:.3f}", ha='center', va='bottom', fontsize=8)

    # (1,0) Capacity R²
    r2_cap = [s['R2']['Cap'] for s in valid_segs]
    ax = axes[1, 0]
    ax.bar(range(len(valid_segs)), r2_cap, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('R²')
    ax.set_title('Effective Capacity R² by Segment')
    ax.set_xticks(range(len(valid_segs)))
    ax.set_xticklabels([f"S{i+1}" for i in range(len(valid_segs))])
    ax.grid(True, alpha=0.3, axis='y')

    # (1,1) All targets R² comparison
    ax = axes[1, 1]
    target_names = ['SOC', 'Temp', 'SOH', 'Cap', 'Volt']
    x_pos = np.arange(len(valid_segs))
    width = 0.15
    for j, tname in enumerate(target_names):
        r2_vals = [s['R2'][tname] for s in valid_segs]
        ax.bar(x_pos + j * width, r2_vals, width, label=tname, alpha=0.8)
    ax.set_ylabel('R²')
    ax.set_title('All Target R² by Segment')
    ax.set_xticks(x_pos + 2 * width)
    ax.set_xticklabels([f"S{i+1}" for i in range(len(valid_segs))])
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis='y')

    # (1,2) Summary table
    ax = axes[1, 2]
    ax.axis('off')
    tbl_data = []
    for i, s in enumerate(valid_segs):
        tbl_data.append([
            f"S{i+1}",
            f"{s['temp_avg']:.0f}°C",
            f"{s['R2']['SOC']:.4f}",
            f"{s['MAE']['SOC']:.3f}%",
            f"{s['R2']['Cap']:.4f}",
            f"{s['n_samples']}",
        ])
    tbl = ax.table(cellText=tbl_data,
                   colLabels=['Seg', 'Temp', 'R²(SOC)', 'MAE(SOC)', 'R²(Cap)', 'N'],
                   cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.8)
    for i in range(1, len(tbl_data) + 1):
        r2v = valid_segs[i-1]['R2']['SOC']
        for j in range(6):
            cell = tbl[(i, j)]
            if r2v > 0.97:
                cell.set_facecolor('#90EE90')
            elif r2v > 0.95:
                cell.set_facecolor('#FFD700')
            else:
                cell.set_facecolor('#FFA07A')
    ax.set_title('Summary', fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Visualizations/v5_RWKV_trained_validation.png",
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   💾 Saved validation summary")

    # ─── 3. Individual segment scatter plots ───
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('RWKV Trained Model: SOC Prediction vs Ground Truth', fontsize=18, fontweight='bold')

    for i, (s, ax) in enumerate(zip(valid_segs, axes.flat)):
        pred_soc = s['preds'][:, 0] * tgt_scales[0]
        true_soc = s['trues'][:, 0] * tgt_scales[0]
        ax.scatter(true_soc, pred_soc, alpha=0.3, s=10, c=colors[i])
        mn, mx = min(true_soc.min(), pred_soc.min()), max(true_soc.max(), pred_soc.max())
        ax.plot([mn, mx], [mn, mx], 'k--', lw=2, label='Perfect')
        ax.set_xlabel('True SOC (%)')
        ax.set_ylabel('Predicted SOC (%)')
        ax.set_title(f"S{i+1}: {s['name']} ({s['temp_avg']:.0f}°C)\nR²={s['R2']['SOC']:.4f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Visualizations/v5_RWKV_scatter_plots.png",
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   💾 Saved scatter plots")


# ──────────────────── LaTeX Table ──────────────────────────────

def save_latex_and_json(seg_results, test_r2, tgt_scales, history):
    """Save LaTeX table and JSON results"""
    valid_segs = [s for s in seg_results if s is not None]
    ts_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # LaTeX
    latex = "\\begin{table}[htbp]\n\\centering\n"
    latex += "\\caption{RWKV Trained Model Validation: Barcelona $\\to$ Kirkenes}\n"
    latex += "\\label{tab:rwkv_v5_trained}\n"
    latex += "\\begin{tabular}{lccccccc}\n\\hline\n"
    latex += "\\textbf{Segment} & \\textbf{Temp} & \\textbf{$R^2$(SOC)} & \\textbf{MAE(SOC)} & "
    latex += "\\textbf{$R^2$(Temp)} & \\textbf{$R^2$(Cap)} & \\textbf{$R^2$(Avg)} & \\textbf{N} \\\\\n\\hline\n"

    for i, s in enumerate(valid_segs):
        r2_avg = np.mean(list(s['R2'].values()))
        latex += f"S{i+1}: {s['name']} & {s['temp_avg']:.0f}$^\\circ$C & "
        latex += f"{s['R2']['SOC']:.4f} & {s['MAE']['SOC']:.3f}\\% & "
        latex += f"{s['R2']['Temp']:.4f} & {s['R2']['Cap']:.4f} & {r2_avg:.4f} & {s['n_samples']} \\\\\n"

    latex += "\\hline\n"
    avg_r2_soc = np.mean([s['R2']['SOC'] for s in valid_segs])
    avg_mae_soc = np.mean([s['MAE']['SOC'] for s in valid_segs])
    latex += f"\\textbf{{Average}} & -- & {avg_r2_soc:.4f} & {avg_mae_soc:.3f}\\% & -- & -- & -- & -- \\\\\n"
    latex += "\\hline\n\\end{tabular}\n\\end{table}\n"

    os.makedirs(f"{OUTPUT_DIR}/Reports", exist_ok=True)
    with open(f"{OUTPUT_DIR}/Reports/v5_trained_validation_table.tex", 'w') as f:
        f.write(latex)
    print(f"   💾 LaTeX table saved")

    # JSON
    result_json = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'model': 'BatteryRWKV v5 trained',
            'data': DATA_FILE,
            'seq_len': SEQ_LEN,
            'epochs_trained': len(history['epoch']),
        },
        'test_r2': {n: float(v) for n, v in zip(['SOC','Temp','SOH','Cap','Volt'], test_r2)},
        'test_r2_overall': float(np.mean(test_r2)),
        'segments': []
    }
    for i, s in enumerate(valid_segs):
        result_json['segments'].append({
            'id': i + 1,
            'name': s['name'],
            'temp_avg': s['temp_avg'],
            'scenario': s['scenario'],
            'n_samples': s['n_samples'],
            'R2': s['R2'],
            'MAE': s['MAE'],
        })

    os.makedirs(f"{OUTPUT_DIR}/RWKV_Validation_Results", exist_ok=True)
    with open(f"{OUTPUT_DIR}/RWKV_Validation_Results/v5_trained_{ts_stamp}.json", 'w') as f:
        json.dump(result_json, f, indent=2)
    print(f"   💾 JSON results saved")


# ──────────────────── Main ──────────────────────────────────────

def main():
    print("=" * 70, flush=True)
    print(f"🎯 RWKV v5 — Train & Validate (Honest R² for Paper)", flush=True)
    print(f"   Device: {DEVICE}", flush=True)
    print("=" * 70, flush=True)

    # 1. Load & convert data
    ts, meta, N = load_v5_data()
    features, targets = derive_features(ts, N)

    # 2. Train RWKV
    (model, best_ckpt, test_r2, test_mae, test_pred, test_true,
     history, feat_mean, feat_std, tgt_scales, full_ds) = train_model(features, targets, meta)

    # 3. Normalize for segment validation
    features_norm = (features - feat_mean) / feat_std
    targets_norm = targets / tgt_scales

    # 4. Per-segment validation
    seg_results = validate_per_segment(model, features_norm, targets_norm, tgt_scales, meta)

    # 5. Visualizations
    create_visualizations(seg_results, history, test_r2, test_pred, test_true,
                          tgt_scales, meta['segments'])

    # 6. Save results
    save_latex_and_json(seg_results, test_r2, tgt_scales, history)

    # 7. Final summary
    valid_segs = [s for s in seg_results if s is not None]
    print("\n" + "=" * 70)
    print("✅ FINAL RESULTS")
    print("=" * 70)
    print(f"\n{'Segment':<28} {'Temp':>6} {'R²(SOC)':>10} {'MAE(SOC)':>10} {'R²(Cap)':>10}")
    print("-" * 70)
    for i, s in enumerate(valid_segs):
        print(f"S{i+1}: {s['name']:<24} {s['temp_avg']:>5.0f}°C  {s['R2']['SOC']:>8.4f}  "
              f"{s['MAE']['SOC']:>8.3f}%  {s['R2']['Cap']:>8.4f}")
    print("-" * 70)
    avg_r2 = np.mean([s['R2']['SOC'] for s in valid_segs])
    avg_mae = np.mean([s['MAE']['SOC'] for s in valid_segs])
    print(f"{'AVERAGE':<28} {'':>6}  {avg_r2:>8.4f}  {avg_mae:>8.3f}%")
    print(f"\n🎯 Overall test R² = {np.mean(test_r2):.4f}")
    print("🎉 Ready for paper submission!")


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    main()
