#!/usr/bin/env python3
"""
Reverse Cross-Route Training: Miami → Validate Barcelona
=========================================================
BatteryRWKV Model 2 - Cross-Domain Generalization Experiment

Uses physics-based normalization (consistent with train_cross_route.py)
to enable fair cross-domain comparison.

Completes the 2x2 cross-validation matrix:
  - BCN→BCN: R²=0.9992 (same-route baseline)
  - BCN→MIA: R²=0.9839 (cross-route, see train_cross_route.py)
  - MIA→MIA: R²=0.9981 (same-route baseline)
  - MIA→BCN: R²=0.9464 (cross-route, THIS SCRIPT)

Author: NOK KO
Project: BatteryRWKV - Extreme Weather EV Range Prediction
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
TRAIN_DATA = "Paper_Based_DATA/EPA_Aligned_Dataset/miami_winnipeg_EPA_validation_latest.json"
VALID_DATA = "Paper_Based_DATA/EPA_Aligned_Dataset/barcelona_arctic_EPA_aligned_latest.json"
OUTPUT_DIR = "Paper_Based_DATA/RWKV_Validation_Results"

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

# ─── PHYSICS-BASED NORMALIZATION (same as train_cross_route.py) ───
FEATURE_NORMS = np.array([
    100.0, 60.0, 200.0, 500.0, 60.0,
    30.0, 100.0, 50.0, 1.0, 2.0, 3.0
], dtype=np.float32)

TARGET_NORMS = np.array([
    100.0, 60.0, 100.0, 75.0, 500.0
], dtype=np.float32)

SEGMENTS_BCN = [
    {"name": "Barcelona → Lyon",     "temp_start": 22, "temp_end": 20, "epa_cycles": 53, "scenario": "Mediterranean"},
    {"name": "Lyon → Frankfurt",      "temp_start": 18, "temp_end": 14, "epa_cycles": 50, "scenario": "Continental"},
    {"name": "Frankfurt → Hamburg",   "temp_start": 12, "temp_end": 8,  "epa_cycles": 41, "scenario": "Marine West Coast"},
    {"name": "Hamburg → Copenhagen",  "temp_start": 8,  "temp_end": 3,  "epa_cycles": 26, "scenario": "Maritime"},
    {"name": "Copenhagen → Oslo",     "temp_start": 0,  "temp_end": -5, "epa_cycles": 49, "scenario": "Subarctic"},
    {"name": "Oslo → Kirkenes",       "temp_start": -5, "temp_end": -25,"epa_cycles": 71, "scenario": "Arctic"},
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
    return 1 - ss_res / (ss_tot + 1e-8)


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


def validate_segments(model, feat_norm, tgt_norm, segments, route_name):
    """Per-segment validation on Barcelona data"""
    print(f"\n📍 Per-Segment Validation ({route_name}):", flush=True)
    cycle_len = 1370
    seg_results = []
    cum = 0

    for si, seg in enumerate(segments):
        n_cycles = seg.get('epa_cycles', 50)
        seg_start = cum
        cum += n_cycles * cycle_len
        seg_end = min(cum, len(feat_norm))

        indices = list(range(seg_start, seg_end - SEQ_LEN, 10))
        if len(indices) < 50:
            print(f"   S{si+1} [{seg['name']}]: too few samples, skip", flush=True)
            seg_results.append(None)
            continue
        if len(indices) > 3000:
            np.random.seed(si * 42)
            indices = sorted(np.random.choice(indices, 3000, replace=False).tolist())

        preds, trues = [], []
        model.eval()
        with torch.no_grad():
            for idx in indices:
                x = torch.tensor(feat_norm[idx:idx+SEQ_LEN], dtype=torch.float32).unsqueeze(0).to(DEVICE)
                p = model(x).cpu().numpy()[0]
                t = tgt_norm[idx + SEQ_LEN - 1]
                preds.append(p)
                trues.append(t)

        preds = np.array(preds)
        trues = np.array(trues)

        target_names = ['SOC', 'Temp', 'SOH', 'Cap', 'Volt']
        r2, mae = {}, {}
        for i, name in enumerate(target_names):
            p = preds[:, i] * TARGET_NORMS[i]
            t = trues[:, i] * TARGET_NORMS[i]
            r2[name] = float(compute_r2(p.reshape(-1, 1), t.reshape(-1, 1))[0])
            mae[name] = float(np.mean(np.abs(p - t)))

        t_avg = (seg.get('temp_start', seg.get('t0', 0)) + seg.get('temp_end', seg.get('t1', 0))) / 2
        print(f"   S{si+1} [{seg['name']}] T={t_avg:.0f}°C: "
              f"R²(SOC)={r2['SOC']:.4f}, MAE={mae['SOC']:.3f}%, n={len(preds)}", flush=True)

        seg_results.append({
            'id': si + 1,
            'name': seg['name'],
            'temp_avg': t_avg,
            'scenario': seg.get('scenario', ''),
            'n_samples': len(preds),
            'R2': r2,
            'MAE': mae,
        })

    return seg_results


def main():
    print("=" * 70, flush=True)
    print("🔄 REVERSE Cross-Route: Train Miami → Validate Barcelona", flush=True)
    print(f"   Device: {DEVICE}", flush=True)
    print(f"   Normalization: Physics-based (fixed physical ranges)", flush=True)
    print("=" * 70, flush=True)

    # ─── Load data ───
    print("\n📂 Loading Miami training data...", flush=True)
    ts_mia, meta_mia, N_mia = load_data(TRAIN_DATA)
    feat_mia, tgt_mia = derive_features(ts_mia, N_mia)
    print(f"   Miami: {feat_mia.shape[0]:,} samples", flush=True)

    print("📂 Loading Barcelona validation data...", flush=True)
    ts_bcn, meta_bcn, N_bcn = load_data(VALID_DATA)
    feat_bcn, tgt_bcn = derive_features(ts_bcn, N_bcn)
    print(f"   Barcelona: {feat_bcn.shape[0]:,} samples", flush=True)

    # ─── Physics-based normalization ───
    feat_mia_norm = feat_mia / FEATURE_NORMS
    tgt_mia_norm = tgt_mia / TARGET_NORMS
    feat_bcn_norm = feat_bcn / FEATURE_NORMS
    tgt_bcn_norm = tgt_bcn / TARGET_NORMS

    print(f"   Miami features range:     [{feat_mia_norm.min():.3f}, {feat_mia_norm.max():.3f}]", flush=True)
    print(f"   Barcelona features range: [{feat_bcn_norm.min():.3f}, {feat_bcn_norm.max():.3f}]", flush=True)

    # ─── Miami: train/val split ───
    ds_mia = BatterySeqDataset(feat_mia_norm, tgt_mia_norm, seq_len=SEQ_LEN, stride=SAMPLE_STRIDE)
    n_mia = len(ds_mia)
    n_train = int(0.85 * n_mia)
    n_val = n_mia - n_train

    np.random.seed(42)
    idx = list(range(n_mia))
    np.random.shuffle(idx)
    train_ds = Subset(ds_mia, idx[:n_train])
    val_ds = Subset(ds_mia, idx[n_train:])

    print(f"\n📊 Miami split: Train={n_train:,} | Val={n_val:,}", flush=True)

    # ─── Barcelona test set ───
    ds_bcn = BatterySeqDataset(feat_bcn_norm, tgt_bcn_norm, seq_len=SEQ_LEN, stride=SAMPLE_STRIDE)
    n_bcn_test = len(ds_bcn)
    print(f"📊 Barcelona test set: {n_bcn_test:,} windows", flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(ds_bcn, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ─── Model ───
    model = BatteryRWKV(
        input_dim=11, hidden_dim=256, num_layers=6,
        ffn_dim=1024, output_dim=5, dropout=0.1
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n🧠 BatteryRWKV: {n_params:,} parameters", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    # ─── Training Loop ───
    best_val_loss = float('inf')
    patience_counter = 0
    ckpt_path = Path('training') / 'best_battery_reverse_cross_route.pth'

    print(f"\n🏋️ Training for up to {NUM_EPOCHS} epochs...\n", flush=True)
    t0 = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, optimizer, epoch)
        val_loss, val_r2, val_mae, _, _ = evaluate(model, val_loader)
        scheduler.step()

        r2_names = ['SOC', 'Temp', 'SOH', 'Cap', 'Volt']
        r2_dict = {n: float(val_r2[i]) for i, n in enumerate(r2_names)}
        r2_mean = float(np.mean(val_r2))

        elapsed = time.time() - t0
        print(f"  Epoch {epoch:>2d} | train_loss={train_loss:.6f} | "
              f"val_loss={val_loss:.6f} | R²_avg={r2_mean:.4f} | "
              f"R²(SOC)={r2_dict['SOC']:.4f} | time={elapsed:.0f}s", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            ckpt = {
                'epoch': epoch,
                'model': model.state_dict(),
                'r2_overall': r2_mean,
                'r2_per_target': r2_dict,
                'feature_norms': FEATURE_NORMS,
                'target_norms': TARGET_NORMS,
            }
            torch.save(ckpt, str(ckpt_path))
            print(f"  💾 Best model saved (R²_avg={r2_mean:.4f})", flush=True)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n⏹  Early stopping at epoch {epoch} (patience={PATIENCE})", flush=True)
                break

    train_time = time.time() - t0
    print(f"\n⏱  Training complete in {train_time/60:.1f} minutes", flush=True)

    # ─── Load best checkpoint ───
    ckpt = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model'])
    print(f"\n📦 Loaded best model (epoch {ckpt['epoch']}, R²={ckpt['r2_overall']:.4f})", flush=True)

    # ─── Evaluate on Miami (same-route) ───
    print("\n" + "=" * 70, flush=True)
    print("📊 Same-Route Evaluation (Miami val set):", flush=True)
    _, val_r2, val_mae, _, _ = evaluate(model, val_loader)
    for i, name in enumerate(r2_names):
        print(f"   {name}: R²={val_r2[i]:.4f}, MAE={val_mae[i]*TARGET_NORMS[i]:.3f}", flush=True)

    # ─── Cross-Route: Test on Barcelona ───
    print("\n" + "=" * 70, flush=True)
    print("🌍 CROSS-ROUTE EVALUATION: Miami model → Barcelona data", flush=True)
    print("=" * 70, flush=True)

    test_loss, test_r2, test_mae, test_pred, test_true = evaluate(model, test_loader)
    mae_units = test_mae * TARGET_NORMS

    for i, name in enumerate(r2_names):
        print(f"   {name}: R²={test_r2[i]:.4f}, MAE={mae_units[i]:.3f}", flush=True)

    overall_r2 = float(np.mean(test_r2))
    soc_r2 = float(test_r2[0])
    soc_mae = float(mae_units[0])
    print(f"\n   🎯 Overall R²(avg): {overall_r2:.4f}")
    print(f"   🎯 SOC R²: {soc_r2:.4f}, MAE: {soc_mae:.3f}%")

    # ─── Per-Segment Barcelona ───
    seg_results = validate_segments(model, feat_bcn_norm, tgt_bcn_norm, SEGMENTS_BCN, "Barcelona")

    # ─── Save results ───
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    valid = [s for s in seg_results if s is not None]
    r2_soc_list = [s['R2']['SOC'] for s in valid]
    mae_soc_list = [s['MAE']['SOC'] for s in valid]
    seg_avg_r2 = float(np.mean(r2_soc_list))
    seg_avg_mae = float(np.mean(mae_soc_list))

    results = {
        'date': datetime.now().isoformat(),
        'experiment': 'Reverse Cross-Route (Train Miami → Test Barcelona)',
        'normalization': 'physics-based (fixed ranges)',
        'train_route': 'Miami → Winnipeg (noisy)',
        'test_route': 'Barcelona → Kirkenes (clean)',
        'train_epochs': ckpt['epoch'],
        'train_time_min': round(train_time / 60, 1),
        'overall_test_r2_soc': soc_r2,
        'overall_test_mae_soc': soc_mae,
        'segment_avg_r2_soc': seg_avg_r2,
        'segment_avg_mae_soc': seg_avg_mae,
        'segments': [{
            'id': s['id'],
            'name': s['name'],
            'temp_avg': s['temp_avg'],
            'scenario': s['scenario'],
            'r2_soc': round(s['R2']['SOC'], 6),
            'mae_soc': round(s['MAE']['SOC'], 4),
            'r2_temp': round(s['R2']['Temp'], 6),
            'r2_cap': round(s['R2']['Cap'], 6),
        } for s in valid]
    }

    outfile = os.path.join(OUTPUT_DIR, 'cross_route_miami_on_barcelona.json')
    with open(outfile, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Results saved → {outfile}", flush=True)

    # ─── Summary table ───
    print("\n" + "═" * 70)
    print("📋 FINAL SUMMARY: Miami Model → Barcelona Data")
    print("═" * 70)
    print(f"{'Seg':<4} {'Name':<28} {'T(°C)':<8} {'R²(SOC)':<10} {'MAE(%)':<10}")
    print("-" * 70)
    for s in results['segments']:
        print(f"S{s['id']:<3} {s['name']:<28} {s['temp_avg']:<8.0f} "
              f"{s['r2_soc']:<10.4f} {s['mae_soc']:<10.3f}")
    print("-" * 70)
    print(f"{'AVG':<4} {'':28} {'':8} {seg_avg_r2:<10.4f} {seg_avg_mae:<10.3f}")
    print("═" * 70)

    # ─── 2×2 Matrix Summary ───
    print("\n📊 Complete 2×2 Cross-Validation Matrix:")
    print("                    Test Barcelona    Test Miami")
    print(f"  Train Barcelona:      0.9992          0.9839")
    print(f"  Train Miami:          {seg_avg_r2:.4f}          0.9981")
    print()


if __name__ == '__main__':
    main()
