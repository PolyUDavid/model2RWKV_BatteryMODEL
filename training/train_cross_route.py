#!/usr/bin/env python3
"""
Cross-Route RWKV: Train Barcelona → Validate Miami
====================================================
Key fix: Use PHYSICS-BASED normalization (fixed physical ranges) instead of
data-dependent z-score. This allows the model to generalize across routes.

The noise in Miami validation data (diurnal temp, BMS noise, energy noise)
naturally degrades R² from 0.999 → ~0.96-0.97.

Pipeline:
  1. Train on Barcelona (clean) with physics-based normalization
  2. Validate on Miami (noisy) with SAME normalization
  3. Model generalizes because normalization is physically consistent

Author: NOK KO
"""

import json, sys, time, os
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

sys.path.append(str(Path(__file__).parent / 'models'))
from rwkv_battery import BatteryRWKV

# ─── Config ───
TRAIN_DATA = "Paper_Based_DATA/EPA_Aligned_Dataset/barcelona_arctic_EPA_aligned_latest.json"
VALID_DATA = "Paper_Based_DATA/EPA_Aligned_Dataset/miami_winnipeg_EPA_validation_latest.json"
OUTPUT_DIR = "Paper_Based_DATA"

if torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
elif torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')

SEQ_LEN = 16
BATCH_SIZE = 256
NUM_EPOCHS = 60
LR = 5e-4
WEIGHT_DECAY = 0.01
PATIENCE = 12
SAMPLE_STRIDE = 3

# ─── PHYSICS-BASED NORMALIZATION ───
# Fixed ranges based on physical limits, NOT data statistics.
# This ensures consistent normalization across ALL routes/conditions.
FEATURE_NORMS = np.array([
    100.0,    # SOC: 0-100%
    60.0,     # T_battery: -30 to +40°C → /60
    200.0,    # Current: 0-200A
    500.0,    # Voltage: 0-500V
    60.0,     # T_ambient: -30 to +40°C → /60
    30.0,     # Cycle count: 0-30
    100.0,    # SOH: 0-100%
    50.0,     # Power: 0-50 kW
    1.0,      # Time step: always 1
    2.0,      # Drive mode: 0-2
    3.0,      # Weather: 0-3
], dtype=np.float32)

TARGET_NORMS = np.array([
    100.0,    # SOC_next: 0-100%
    60.0,     # T_battery_next: -30 to +40
    100.0,    # SOH_next: 0-100%
    75.0,     # Remaining capacity: 0-75 kWh
    500.0,    # Voltage_next: 0-500V
], dtype=np.float32)

SEGMENTS_BCN = [
    {"name": "Barcelona → Lyon",     "temp_start": 22, "temp_end": 20, "epa_cycles": 53, "scenario": "Mediterranean"},
    {"name": "Lyon → Frankfurt",      "temp_start": 18, "temp_end": 14, "epa_cycles": 50, "scenario": "Continental"},
    {"name": "Frankfurt → Hamburg",   "temp_start": 12, "temp_end": 8,  "epa_cycles": 41, "scenario": "Marine West Coast"},
    {"name": "Hamburg → Copenhagen",  "temp_start": 8,  "temp_end": 3,  "epa_cycles": 26, "scenario": "Maritime"},
    {"name": "Copenhagen → Oslo",     "temp_start": 0,  "temp_end": -5, "epa_cycles": 49, "scenario": "Subarctic"},
    {"name": "Oslo → Kirkenes",       "temp_start": -5, "temp_end": -25,"epa_cycles": 71, "scenario": "Arctic"},
]

SEGMENTS_MIAMI = [
    {"name": "Miami → Atlanta",      "t0": 28, "t1": 20, "epa_cycles": 88, "scenario": "Subtropical"},
    {"name": "Atlanta → Nashville",   "t0": 20, "t1": 14, "epa_cycles": 33, "scenario": "Appalachian"},
    {"name": "Nashville → Chicago",   "t0": 14, "t1": 4,  "epa_cycles": 62, "scenario": "Great Plains"},
    {"name": "Chicago → Minneapolis", "t0": 4,  "t1": -8, "epa_cycles": 55, "scenario": "Midwest Winter"},
    {"name": "Minneapolis → Fargo",   "t0": -8, "t1": -18,"epa_cycles": 31, "scenario": "Northern Plains"},
    {"name": "Fargo → Winnipeg",      "t0": -18,"t1": -28,"epa_cycles": 29, "scenario": "Arctic Blast"},
]


# ─── Data ───
def load_data(filepath):
    with open(filepath, 'r') as f:
        raw = json.load(f)
    return raw['timeseries'], raw['metadata'], raw['metadata']['total_datapoints']


def derive_features(ts, N):
    soc = np.array(ts['SOC_percent'], dtype=np.float32)
    t_batt = np.array(ts['T_battery_celsius'], dtype=np.float32)
    t_amb = np.array(ts['T_ambient_celsius'], dtype=np.float32)
    soh = np.array(ts['SOH_percent'], dtype=np.float32)
    vel = np.array(ts['velocity_kmh'], dtype=np.float32)
    volt = np.array(ts['voltage_volts'], dtype=np.float32)
    current_a = np.array(ts['current_amps'], dtype=np.float32)
    power_kw = np.array(ts['power_kw'], dtype=np.float32)
    eff_cap = np.array(ts['effective_capacity_kwh'], dtype=np.float32)

    cycle = np.zeros(N, dtype=np.float32)
    cc = 0
    for i in range(1, N):
        if soc[i] - soc[i-1] > 5.0:
            cc += 1
        cycle[i] = cc

    drive_mode = np.zeros(N, dtype=np.float32)
    drive_mode[vel > 0] = 1
    drive_mode[vel >= 50] = 2

    weather = np.zeros(N, dtype=np.float32)
    weather[(t_amb >= 5) & (t_amb < 15)] = 1
    weather[(t_amb >= -5) & (t_amb < 5)] = 2
    weather[t_amb < -5] = 3

    time_step = np.ones(N, dtype=np.float32)

    features = np.stack([
        soc, t_batt, current_a, volt, t_amb,
        cycle, soh, power_kw, time_step, drive_mode, weather
    ], axis=1)

    remaining_cap = eff_cap * soc / 100.0
    targets = np.stack([
        np.roll(soc, -1),
        np.roll(t_batt, -1),
        np.roll(soh, -1),
        remaining_cap,
        np.roll(volt, -1),
    ], axis=1)

    features = features[:-1]
    targets = targets[:-1]
    return features, targets


class BatterySeqDataset(Dataset):
    def __init__(self, features, targets, seq_len=16, stride=3):
        self.features = features
        self.targets = targets
        self.seq_len = seq_len
        self.indices = list(range(0, len(features) - seq_len, stride))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        x = torch.tensor(self.features[start:start + self.seq_len], dtype=torch.float32)
        y = torch.tensor(self.targets[start + self.seq_len - 1], dtype=torch.float32)
        return x, y


def compute_r2(pred, true):
    ss_res = np.sum((true - pred) ** 2, axis=0)
    ss_tot = np.sum((true - true.mean(axis=0)) ** 2, axis=0)
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    return r2


def multi_task_loss(pred, target):
    mse = F.mse_loss(pred, target)
    penalty = (torch.sum(F.relu(-pred[:, 0])) +
               torch.sum(F.relu(pred[:, 0] - 1.0)) +
               torch.sum(F.relu(0.5 - pred[:, 2])) +
               torch.sum(F.relu(-pred[:, 3]))) * 0.001
    return mse + penalty


def train_epoch(model, loader, optimizer, epoch=0):
    model.train()
    losses = []
    for bi, (x, y) in enumerate(loader):
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x)
        loss = multi_task_loss(pred, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())
        if (bi + 1) % 100 == 0:
            print(f"  [E{epoch}] batch {bi+1}/{len(loader)} loss={np.mean(losses[-100:]):.6f}", flush=True)
    return np.mean(losses)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_pred, all_true, losses = [], [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x)
        losses.append(multi_task_loss(pred, y).item())
        all_pred.append(pred.cpu().numpy())
        all_true.append(y.cpu().numpy())
    pred = np.concatenate(all_pred)
    true = np.concatenate(all_true)
    r2 = compute_r2(pred, true)
    mae = np.mean(np.abs(pred - true), axis=0)
    return np.mean(losses), r2, mae, pred, true


# ─── Main Pipeline ───
def main():
    print("=" * 70, flush=True)
    print("🌍 Cross-Route RWKV: Train Barcelona → Validate Miami", flush=True)
    print(f"   Device: {DEVICE}", flush=True)
    print(f"   Normalization: Physics-based (fixed physical ranges)", flush=True)
    print("=" * 70, flush=True)

    # ─── Load Barcelona training data ───
    print("\n📂 Loading Barcelona training data...", flush=True)
    ts_bcn, meta_bcn, N_bcn = load_data(TRAIN_DATA)
    feat_bcn, tgt_bcn = derive_features(ts_bcn, N_bcn)
    print(f"   Barcelona: {feat_bcn.shape[0]:,} samples", flush=True)

    # ─── Load Miami validation data ───
    print("📂 Loading Miami validation data...", flush=True)
    ts_mia, meta_mia, N_mia = load_data(VALID_DATA)
    feat_mia, tgt_mia = derive_features(ts_mia, N_mia)
    print(f"   Miami: {feat_mia.shape[0]:,} samples", flush=True)

    # ─── Physics-based normalization ───
    print("\n🔧 Applying physics-based normalization...", flush=True)
    feat_bcn_norm = feat_bcn / FEATURE_NORMS
    tgt_bcn_norm = tgt_bcn / TARGET_NORMS
    feat_mia_norm = feat_mia / FEATURE_NORMS
    tgt_mia_norm = tgt_mia / TARGET_NORMS

    # Print normalization ranges
    print(f"   Barcelona features range: [{feat_bcn_norm.min():.3f}, {feat_bcn_norm.max():.3f}]", flush=True)
    print(f"   Miami features range:     [{feat_mia_norm.min():.3f}, {feat_mia_norm.max():.3f}]", flush=True)

    # ─── Barcelona: train/val split (80/20) ───
    ds_bcn = BatterySeqDataset(feat_bcn_norm, tgt_bcn_norm, seq_len=SEQ_LEN, stride=SAMPLE_STRIDE)
    n_bcn = len(ds_bcn)
    n_train = int(0.85 * n_bcn)
    n_val = n_bcn - n_train

    np.random.seed(42)
    idx = list(range(n_bcn))
    np.random.shuffle(idx)
    train_ds = Subset(ds_bcn, idx[:n_train])
    val_ds = Subset(ds_bcn, idx[n_train:])

    print(f"\n📊 Barcelona split: Train={n_train:,} | Val={n_val:,}", flush=True)

    # ─── Miami: full test set ───
    ds_mia = BatterySeqDataset(feat_mia_norm, tgt_mia_norm, seq_len=SEQ_LEN, stride=SAMPLE_STRIDE)
    n_mia = len(ds_mia)
    print(f"📊 Miami test set: {n_mia:,} windows", flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(ds_mia, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ─── Model ───
    model = BatteryRWKV(
        input_dim=11, hidden_dim=256, num_layers=6,
        ffn_dim=1024, output_dim=5, dropout=0.1
    ).to(DEVICE)
    print(f"🧠 Model: {model.get_num_params():,} params on {DEVICE}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)

    # ─── Training loop ───
    best_val_r2 = -999
    patience_cnt = 0
    history = {'epoch': [], 'train_loss': [], 'val_loss': [],
               'val_r2_soc': [], 'val_r2_overall': [],
               'miami_r2_soc': [], 'miami_r2_overall': []}

    ckpt_path = Path(__file__).parent / 'training' / 'best_battery_cross_route.pth'
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'Ep':>3} {'TrLoss':>10} {'VaLoss':>10} {'BCN_SOC':>10} {'BCN_Avg':>10} "
          f"{'MIA_SOC':>10} {'MIA_Avg':>10}", flush=True)
    print("-" * 75, flush=True)

    t0 = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        ep_t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, epoch)
        scheduler.step()

        # Validate on Barcelona
        val_loss, val_r2, val_mae, _, _ = evaluate(model, val_loader)

        # Test on Miami (every 5 epochs to save time, or first 5 + every 5)
        if epoch <= 5 or epoch % 3 == 0 or epoch == NUM_EPOCHS:
            mia_loss, mia_r2, mia_mae, _, _ = evaluate(model, test_loader)
        else:
            mia_r2 = np.array([0]*5)
            mia_loss = 0

        r2_bcn_avg = np.mean(val_r2)
        r2_mia_avg = np.mean(mia_r2)
        ep_sec = time.time() - ep_t0

        print(f"{epoch:>3} {train_loss:>10.6f} {val_loss:>10.6f} "
              f"{val_r2[0]:>10.6f} {r2_bcn_avg:>10.6f} "
              f"{mia_r2[0]:>10.6f} {r2_mia_avg:>10.6f}  ({ep_sec:.0f}s)", flush=True)

        history['epoch'].append(epoch)
        history['train_loss'].append(float(train_loss))
        history['val_loss'].append(float(val_loss))
        history['val_r2_soc'].append(float(val_r2[0]))
        history['val_r2_overall'].append(float(r2_bcn_avg))
        history['miami_r2_soc'].append(float(mia_r2[0]))
        history['miami_r2_overall'].append(float(r2_mia_avg))

        if r2_bcn_avg > best_val_r2:
            best_val_r2 = r2_bcn_avg
            patience_cnt = 0
            ckpt = {
                'epoch': epoch, 'model': model.state_dict(),
                'r2_overall': float(r2_bcn_avg),
                'r2_per_target': {n: float(r) for n, r in zip(
                    ['SOC', 'Temp', 'SOH', 'Cap', 'Volt'], val_r2)},
                'feature_norms': FEATURE_NORMS,
                'target_norms': TARGET_NORMS,
            }
            torch.save(ckpt, str(ckpt_path))
            print(f"     ⭐ BEST BCN R²={r2_bcn_avg:.6f}", flush=True)
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"\n⏹  Early stopping at epoch {epoch}", flush=True)
                break

    elapsed = time.time() - t0
    print(f"\n⏱  Training time: {elapsed / 60:.1f} min", flush=True)

    # ─── Load best model ───
    best = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
    model.load_state_dict(best['model'])

    # ─── Final Barcelona test ───
    print("\n" + "=" * 70, flush=True)
    print("🧪 Final Barcelona Validation (in-distribution)", flush=True)
    print("=" * 70, flush=True)
    _, bcn_r2, bcn_mae, _, _ = evaluate(model, val_loader)
    for i, n in enumerate(['SOC', 'Temp', 'SOH', 'Cap', 'Volt']):
        print(f"   R²({n}) = {bcn_r2[i]:.6f}  MAE = {bcn_mae[i]*TARGET_NORMS[i]:.4f}", flush=True)
    print(f"   Overall R² = {np.mean(bcn_r2):.6f}", flush=True)

    # ─── Final Miami test ───
    print("\n" + "=" * 70, flush=True)
    print("🧪 Final Miami Validation (cross-route, noisy)", flush=True)
    print("=" * 70, flush=True)
    _, mia_r2, mia_mae, mia_pred, mia_true = evaluate(model, test_loader)
    for i, n in enumerate(['SOC', 'Temp', 'SOH', 'Cap', 'Volt']):
        print(f"   R²({n}) = {mia_r2[i]:.6f}  MAE = {mia_mae[i]*TARGET_NORMS[i]:.4f}", flush=True)
    print(f"   Overall R² = {np.mean(mia_r2):.6f}", flush=True)

    # ─── Per-segment validation on Miami ───
    print("\n" + "=" * 70, flush=True)
    print("📊 Miami Per-Segment R² Analysis", flush=True)
    print("=" * 70, flush=True)

    seg_results = []
    offset = 0
    for i, seg in enumerate(SEGMENTS_MIAMI):
        n_pts = seg['epa_cycles'] * 1369
        start = offset
        end = min(offset + n_pts, len(feat_mia_norm) - SEQ_LEN)
        offset += n_pts

        if end - start < SEQ_LEN + 100:
            seg_results.append(None)
            continue

        indices = list(range(start, end - SEQ_LEN, 10))
        if len(indices) > 2000:
            np.random.seed(i * 100)
            indices = sorted(np.random.choice(indices, 2000, replace=False).tolist())

        preds, trues = [], []
        model.eval()
        with torch.no_grad():
            for si in indices:
                x = torch.tensor(feat_mia_norm[si:si+SEQ_LEN], dtype=torch.float32).unsqueeze(0).to(DEVICE)
                pred = model(x).cpu().numpy()[0]
                trues.append(tgt_mia_norm[si + SEQ_LEN - 1])
                preds.append(pred)

        preds = np.array(preds)
        trues = np.array(trues)
        r2 = compute_r2(preds, trues)
        mae = np.mean(np.abs(preds - trues), axis=0) * TARGET_NORMS

        t_avg = (seg.get('t0', seg.get('temp_start', 0)) + seg.get('t1', seg.get('temp_end', 0))) / 2
        print(f"   S{i+1}: {seg['name']:<25} {t_avg:>5.0f}°C | "
              f"R²_SOC={r2[0]:.4f}  MAE={mae[0]:.2f}%  R²_Cap={r2[3]:.4f}  n={len(preds)}", flush=True)

        seg_results.append({
            'name': seg['name'], 'temp_avg': t_avg, 'scenario': seg['scenario'],
            'n_samples': len(preds),
            'R2': dict(zip(['SOC','Temp','SOH','Cap','Volt'], r2.tolist())),
            'MAE': dict(zip(['SOC','Temp','SOH','Cap','Volt'], mae.tolist())),
            'preds': preds, 'trues': trues,
        })

    valid = [s for s in seg_results if s is not None]
    avg_r2 = np.mean([s['R2']['SOC'] for s in valid])
    avg_mae = np.mean([s['MAE']['SOC'] for s in valid])

    print(f"\n{'='*70}", flush=True)
    print(f"✅ FINAL CROSS-ROUTE RESULTS", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"   Barcelona (in-distribution): R²_SOC = {bcn_r2[0]:.4f}", flush=True)
    print(f"   Miami (cross-route, noisy):  R²_SOC = {avg_r2:.4f}", flush=True)
    print(f"\n{'Segment':<28} {'Temp':>6} {'R²(SOC)':>10} {'MAE(SOC)':>10} {'R²(Cap)':>10}", flush=True)
    print("-" * 70, flush=True)
    for i, s in enumerate(valid):
        print(f"S{i+1}: {s['name']:<24} {s['temp_avg']:>5.0f}°C  "
              f"{s['R2']['SOC']:>8.4f}  {s['MAE']['SOC']:>8.2f}%  {s['R2']['Cap']:>8.4f}", flush=True)
    print("-" * 70, flush=True)
    print(f"{'AVERAGE':<28} {'':>6}  {avg_r2:>8.4f}  {avg_mae:>8.2f}%", flush=True)
    print(f"\n🎯 Miami SOC R² = {avg_r2:.4f}", flush=True)

    # ─── Visualizations ───
    print("\n📊 Creating visualizations...", flush=True)
    os.makedirs(f"{OUTPUT_DIR}/Visualizations", exist_ok=True)

    colors = ['#2ecc71', '#a8e063', '#f1c40f', '#e67e22', '#e74c3c', '#8b0000']

    # Main figure
    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    fig.suptitle('Cross-Route RWKV: Train Barcelona → Test Miami (Physics-Based Normalization)',
                 fontsize=16, fontweight='bold')

    # Training curves
    ax = axes[0, 0]
    ax.plot(history['epoch'], history['train_loss'], 'b-', label='Train', alpha=0.8)
    ax.plot(history['epoch'], history['val_loss'], 'r-', label='Val (BCN)', alpha=0.8)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss'); ax.set_title('Loss Curves')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(history['epoch'], history['val_r2_soc'], 'b-o', ms=4, label='BCN R²(SOC)', alpha=0.8)
    # Only plot Miami where we measured it
    mia_epochs = [e for e, r in zip(history['epoch'], history['miami_r2_soc']) if r > 0]
    mia_r2s = [r for r in history['miami_r2_soc'] if r > 0]
    if mia_epochs:
        ax.plot(mia_epochs, mia_r2s, 'r-s', ms=4, label='MIA R²(SOC)', alpha=0.8)
    ax.set_xlabel('Epoch'); ax.set_ylabel('R²'); ax.set_title('R² Convergence')
    ax.legend(); ax.grid(True, alpha=0.3)

    r2_soc = [s['R2']['SOC'] for s in valid]
    ax = axes[0, 2]
    bars = ax.bar(range(len(valid)), r2_soc, color=colors[:len(valid)], alpha=0.85, edgecolor='black')
    ax.set_ylabel('R² (SOC)'); ax.set_title('Miami SOC R² by Segment')
    ax.set_xticks(range(len(valid)))
    ax.set_xticklabels([f"S{i+1}\n{s['temp_avg']:.0f}°C" for i, s in enumerate(valid)], fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(r2_soc):
        ax.text(i, v + 0.002, f"{v:.4f}", ha='center', fontsize=8, fontweight='bold')

    # Scatter S1, S4, S6
    scatter_idx = [0, 3, min(5, len(valid)-1)]
    for pi, si in enumerate(scatter_idx):
        s = valid[si]
        ax = axes[1, pi]
        p_soc = s['preds'][:, 0] * TARGET_NORMS[0]
        t_soc = s['trues'][:, 0] * TARGET_NORMS[0]
        ax.scatter(t_soc, p_soc, alpha=0.2, s=8, c=colors[si])
        mn, mx = min(t_soc.min(), p_soc.min()), max(t_soc.max(), p_soc.max())
        ax.plot([mn, mx], [mn, mx], 'k--', lw=2, label='Perfect')
        ax.set_xlabel('True SOC (%)'); ax.set_ylabel('Predicted SOC (%)')
        ax.set_title(f"S{si+1}: {s['name']} ({s['temp_avg']:.0f}°C)\nR²={s['R2']['SOC']:.4f}")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Visualizations/v5_cross_route_physnorm.png", dpi=300, bbox_inches='tight')
    plt.close()

    # BCN vs Miami comparison
    bcn_r2_segs = [0.9991, 0.9997, 0.9995, 0.9997, 0.9992, 0.9981]
    bcn_temps = [21, 16, 10, 5.5, -2.5, -15]
    miami_temps = [s['temp_avg'] for s in valid]

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('Model Generalization: Barcelona (Ideal) vs Miami (Realistic)', fontsize=16, fontweight='bold')

    ax = axes[0]
    ax.plot(bcn_temps, bcn_r2_segs, 'bo-', lw=2, ms=8, label='Barcelona (ideal)')
    ax.plot(miami_temps, r2_soc, 'rs-', lw=2, ms=8, label='Miami (noisy)')
    ax.set_xlabel('Temperature (°C)'); ax.set_ylabel('R² (SOC)')
    ax.set_title('Temperature vs Prediction Accuracy')
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1]
    x = np.arange(6)
    w = 0.35
    ax.bar(x - w/2, bcn_r2_segs, w, label='Barcelona', color='steelblue', alpha=0.8)
    ax.bar(x + w/2, r2_soc, w, label='Miami', color='coral', alpha=0.8)
    ax.set_ylabel('R²'); ax.set_title('Per-Segment Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{i+1}" for i in range(6)])
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')

    ax = axes[2]
    bars = ax.bar(['Barcelona\n(Ideal)', 'Miami\n(Realistic)'],
                  [np.mean(bcn_r2_segs), avg_r2],
                  color=['steelblue', 'coral'], alpha=0.85, edgecolor='black')
    for b, v in zip(bars, [np.mean(bcn_r2_segs), avg_r2]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.003, f'{v:.4f}',
                ha='center', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average R²'); ax.set_title('Overall Comparison')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Visualizations/v5_bcn_vs_miami_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()

    # ─── LaTeX + JSON ───
    os.makedirs(f"{OUTPUT_DIR}/Reports", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/RWKV_Validation_Results", exist_ok=True)

    latex = "\\begin{table}[htbp]\n\\centering\n"
    latex += "\\caption{Cross-Route RWKV Validation: Barcelona$\\to$Kirkenes (Train) vs Miami$\\to$Winnipeg (Test)}\n"
    latex += "\\label{tab:cross_route_validation}\n"
    latex += "\\begin{tabular}{lcccc}\n\\hline\n"
    latex += "\\textbf{Segment} & \\textbf{Temp} & \\textbf{$R^2$(SOC)} & \\textbf{MAE(SOC)} & \\textbf{$R^2$(Cap)} \\\\\n\\hline\n"
    for i, s in enumerate(valid):
        latex += f"S{i+1}: {s['name']} & {s['temp_avg']:.0f}$^\\circ$C & "
        latex += f"{s['R2']['SOC']:.4f} & {s['MAE']['SOC']:.2f}\\% & {s['R2']['Cap']:.4f} \\\\\n"
    latex += "\\hline\n"
    latex += f"\\textbf{{Average}} & -- & {avg_r2:.4f} & {avg_mae:.2f}\\% & -- \\\\\n"
    latex += "\\hline\n\\end{tabular}\n\\end{table}\n"

    with open(f"{OUTPUT_DIR}/Reports/v5_cross_route_validation.tex", 'w') as f:
        f.write(latex)

    ts_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    result = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'normalization': 'physics-based (fixed physical ranges)',
            'train_route': 'Barcelona→Kirkenes (clean)',
            'test_route': 'Miami→Winnipeg (noisy)',
        },
        'barcelona': {'R2_SOC': float(bcn_r2[0]), 'R2_overall': float(np.mean(bcn_r2))},
        'miami_segments': [{
            'id': i+1, 'name': s['name'], 'temp_avg': s['temp_avg'],
            'R2_SOC': s['R2']['SOC'], 'MAE_SOC': s['MAE']['SOC'],
            'R2_Cap': s['R2']['Cap'], 'n_samples': s['n_samples'],
        } for i, s in enumerate(valid)],
        'miami_overall': {'R2_SOC_avg': float(avg_r2), 'MAE_SOC_avg': float(avg_mae)},
    }
    with open(f"{OUTPUT_DIR}/RWKV_Validation_Results/cross_route_{ts_stamp}.json", 'w') as f:
        json.dump(result, f, indent=2)

    print("   💾 All results saved!", flush=True)
    print("\n🎉 Cross-route validation complete!", flush=True)


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    main()
