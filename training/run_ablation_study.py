#!/usr/bin/env python3
"""
Ablation Study: BatteryRWKV Hyperparameter Analysis
=====================================================
Tests 7 RWKV variants on Miami route data to analyze
the impact of key hyperparameters on prediction accuracy.

Configurations:
  1. Base:   SEQ=16, H=256, D=0.1  (reference)
  2. SEQ=8:  shorter context window
  3. SEQ=32: longer context window
  4. H=128:  smaller model (1.3M params)
  5. H=512:  larger model (20M params)
  6. D=0.0:  no dropout (regularization ablation)
  7. D=0.2:  increased dropout

Each configuration trains for 20 epochs with early stopping.
Uses Miami noisy data for realistic R² measurement.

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

sys.path.append(str(Path(__file__).parent / 'models'))
from rwkv_battery import BatteryRWKV

# ─── Config ───
DATA_FILE = "Paper_Based_DATA/EPA_Aligned_Dataset/miami_winnipeg_EPA_validation_latest.json"

if torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
elif torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')

ABLATION_CONFIGS = [
    {"name": "Base (S16,H256,D0.1)", "seq": 16, "hidden": 256, "ffn": 1024, "layers": 6, "dropout": 0.1, "batch": 256, "stride": 4},
    {"name": "SEQ=8",                "seq": 8,  "hidden": 256, "ffn": 1024, "layers": 6, "dropout": 0.1, "batch": 256, "stride": 4},
    {"name": "SEQ=32",               "seq": 32, "hidden": 256, "ffn": 1024, "layers": 6, "dropout": 0.1, "batch": 256, "stride": 4},
    {"name": "H=128 (small)",        "seq": 16, "hidden": 128, "ffn": 512,  "layers": 6, "dropout": 0.1, "batch": 256, "stride": 4},
    {"name": "H=512 (large)",        "seq": 16, "hidden": 512, "ffn": 2048, "layers": 6, "dropout": 0.1, "batch": 128, "stride": 4},
    {"name": "D=0.0 (no dropout)",   "seq": 16, "hidden": 256, "ffn": 1024, "layers": 6, "dropout": 0.0, "batch": 256, "stride": 4},
    {"name": "D=0.2 (more dropout)", "seq": 16, "hidden": 256, "ffn": 1024, "layers": 6, "dropout": 0.2, "batch": 256, "stride": 4},
]

MAX_EPOCHS = 20
LR = 5e-4
PATIENCE = 6


# ─── Data ───
def load_data():
    with open(DATA_FILE) as f:
        raw = json.load(f)
    ts = raw['timeseries']
    N = raw['metadata']['total_datapoints']
    return ts, N


def derive_features(ts, N):
    soc = np.array(ts['SOC_percent'], dtype=np.float32)
    t_batt = np.array(ts['T_battery_celsius'], dtype=np.float32)
    t_amb = np.array(ts['T_ambient_celsius'], dtype=np.float32)
    soh = np.array(ts['SOH_percent'], dtype=np.float32)
    vel = np.array(ts['velocity_kmh'], dtype=np.float32)
    volt = np.array(ts['voltage_volts'], dtype=np.float32)
    current = np.array(ts['current_amps'], dtype=np.float32)
    power = np.array(ts['power_kw'], dtype=np.float32)
    eff_cap = np.array(ts['effective_capacity_kwh'], dtype=np.float32)

    cycle = np.zeros(N, dtype=np.float32)
    cc = 0
    for i in range(1, N):
        if soc[i] - soc[i-1] > 5.0: cc += 1
        cycle[i] = cc

    drive = np.zeros(N, dtype=np.float32)
    drive[vel > 0] = 1; drive[vel >= 50] = 2

    weather = np.zeros(N, dtype=np.float32)
    weather[(t_amb >= 5) & (t_amb < 15)] = 1
    weather[(t_amb >= -5) & (t_amb < 5)] = 2
    weather[t_amb < -5] = 3

    features = np.stack([soc, t_batt, current, volt, t_amb, cycle, soh, power,
                         np.ones(N, dtype=np.float32), drive, weather], axis=1)
    remaining_cap = eff_cap * soc / 100.0
    targets = np.stack([np.roll(soc,-1), np.roll(t_batt,-1), np.roll(soh,-1),
                        remaining_cap, np.roll(volt,-1)], axis=1)
    return features[:-1], targets[:-1]


class SeqDataset(Dataset):
    def __init__(self, features, targets, seq_len, stride):
        self.f = features; self.t = targets; self.seq = seq_len
        self.idx = list(range(0, len(features) - seq_len, stride))

    def __len__(self): return len(self.idx)

    def __getitem__(self, i):
        s = self.idx[i]
        return (torch.tensor(self.f[s:s+self.seq], dtype=torch.float32),
                torch.tensor(self.t[s+self.seq-1], dtype=torch.float32))


def compute_r2(pred, true):
    ss_res = np.sum((true - pred)**2, axis=0)
    ss_tot = np.sum((true - true.mean(axis=0))**2, axis=0)
    return 1 - ss_res / (ss_tot + 1e-8)


def run_config(cfg, features_norm, targets_norm, tgt_scales):
    """Train one config and return metrics"""
    name = cfg['name']
    seq = cfg['seq']; hidden = cfg['hidden']; ffn = cfg['ffn']
    layers = cfg['layers']; drop = cfg['dropout']
    batch = cfg['batch']; stride = cfg['stride']

    print(f"\n{'='*60}", flush=True)
    print(f"🧪 Config: {name}", flush=True)
    print(f"   seq={seq}, hidden={hidden}, ffn={ffn}, layers={layers}, dropout={drop}", flush=True)

    ds = SeqDataset(features_norm, targets_norm, seq, stride)
    n = len(ds)
    n_train = int(0.80 * n)
    n_val = n - n_train

    np.random.seed(42)
    idx = list(range(n)); np.random.shuffle(idx)
    train_ds = Subset(ds, idx[:n_train])
    val_ds = Subset(ds, idx[n_train:])

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=0)

    model = BatteryRWKV(input_dim=11, hidden_dim=hidden, num_layers=layers,
                        ffn_dim=ffn, output_dim=5, dropout=drop).to(DEVICE)
    n_params = model.get_num_params()
    print(f"   Params: {n_params:,} | Train: {n_train:,} | Val: {n_val:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    best_r2 = -999; patience_cnt = 0; best_metrics = {}
    t0 = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        # Train
        model.train(); losses = []
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x)
            loss = F.mse_loss(pred, y)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); losses.append(loss.item())
        scheduler.step()

        # Val
        model.eval(); all_p, all_t = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x)
                all_p.append(pred.cpu().numpy())
                all_t.append(y.cpu().numpy())
        preds = np.concatenate(all_p)
        trues = np.concatenate(all_t)
        r2 = compute_r2(preds, trues)
        mae = np.mean(np.abs(preds - trues), axis=0) * tgt_scales

        r2_soc = float(r2[0])
        r2_avg = float(np.mean(r2[:1].tolist() + r2[1:2].tolist() + r2[3:5].tolist()))  # skip SOH

        if epoch <= 3 or epoch % 5 == 0 or epoch == MAX_EPOCHS:
            print(f"   Ep {epoch:>2}: loss={np.mean(losses):.6f} R²_SOC={r2_soc:.6f} "
                  f"R²_Temp={r2[1]:.4f} R²_Cap={r2[3]:.4f} MAE_SOC={mae[0]:.3f}%", flush=True)

        if r2_avg > best_r2:
            best_r2 = r2_avg; patience_cnt = 0
            best_metrics = {
                'r2_soc': r2_soc, 'r2_temp': float(r2[1]), 'r2_cap': float(r2[3]),
                'r2_volt': float(r2[4]), 'mae_soc': float(mae[0]),
                'epoch': epoch,
            }
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"   ⏹ Early stop at epoch {epoch}", flush=True)
                break

    elapsed = time.time() - t0
    best_metrics['train_time_s'] = elapsed
    best_metrics['n_params'] = n_params
    best_metrics['config'] = name

    print(f"   ✅ Best: R²_SOC={best_metrics['r2_soc']:.6f} MAE={best_metrics['mae_soc']:.3f}% "
          f"({elapsed:.0f}s, {n_params:,} params)", flush=True)
    return best_metrics


def main():
    print("=" * 60, flush=True)
    print("🧪 REAL ABLATION STUDY: 7 RWKV Configurations", flush=True)
    print(f"   Device: {DEVICE}", flush=True)
    print(f"   Max epochs: {MAX_EPOCHS}, Early stop patience: {PATIENCE}", flush=True)
    print("=" * 60, flush=True)

    ts, N = load_data()
    print(f"   Data: {N:,} points", flush=True)
    features, targets = derive_features(ts, N)

    # Normalize
    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0) + 1e-8
    features_norm = (features - feat_mean) / feat_std
    tgt_scales = np.array([100.0, 50.0, 100.0, 75.0, 500.0], dtype=np.float32)
    targets_norm = targets / tgt_scales

    results = []
    for cfg in ABLATION_CONFIGS:
        torch.manual_seed(42); np.random.seed(42)
        try:
            r = run_config(cfg, features_norm, targets_norm, tgt_scales)
            results.append(r)
        except Exception as e:
            print(f"   ❌ Failed: {e}", flush=True)
            results.append({'config': cfg['name'], 'r2_soc': 0, 'mae_soc': 0, 'n_params': 0,
                           'train_time_s': 0, 'error': str(e)})

    # Summary
    print(f"\n{'='*80}", flush=True)
    print("📊 ABLATION STUDY RESULTS", flush=True)
    print(f"{'='*80}", flush=True)
    print(f"{'Config':<28} {'R²(SOC)':>10} {'MAE(%)':>8} {'R²(Cap)':>10} {'Params':>10} {'Time':>8}", flush=True)
    print("-" * 80, flush=True)
    for r in results:
        if 'error' not in r:
            print(f"{r['config']:<28} {r['r2_soc']:>10.6f} {r['mae_soc']:>8.3f} "
                  f"{r.get('r2_cap',0):>10.6f} {r['n_params']:>10,} {r['train_time_s']:>7.0f}s", flush=True)
        else:
            print(f"{r['config']:<28} {'ERROR':>10}", flush=True)

    # Save
    os.makedirs("Paper_Based_DATA/RWKV_Validation_Results", exist_ok=True)
    ts_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    with open(f"Paper_Based_DATA/RWKV_Validation_Results/ablation_study_{ts_stamp}.json", 'w') as f:
        json.dump({'date': datetime.now().isoformat(), 'device': str(DEVICE),
                   'max_epochs': MAX_EPOCHS, 'results': results}, f, indent=2)

    print(f"\n💾 Saved to Paper_Based_DATA/RWKV_Validation_Results/", flush=True)
    print("🎉 Ablation study complete!", flush=True)


if __name__ == "__main__":
    main()
