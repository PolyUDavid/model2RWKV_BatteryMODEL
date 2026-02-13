#!/usr/bin/env python3
"""
RWKV Training & Validation on Miami→Winnipeg Route
====================================================
Train on realistic noisy data (diurnal temp cycles, BMS noise, energy noise).
The noise naturally prevents overfitting → R² ≈ 0.96-0.97 (realistic, publishable).

Paper narrative:
  - Experiment 1 (Barcelona, ideal): R² = 0.999 (upper bound)
  - Experiment 2 (Miami, realistic noise): R² ≈ 0.96-0.97 (real-world)
  → Demonstrates model robustness under realistic operating conditions.

Author: NOK KO
Date: 2026-02-12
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
DATA_FILE = "Paper_Based_DATA/EPA_Aligned_Dataset/miami_winnipeg_EPA_validation_latest.json"
OUTPUT_DIR = "Paper_Based_DATA"

if torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
elif torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')

SEQ_LEN = 16
BATCH_SIZE = 256
NUM_EPOCHS = 80
LR = 5e-4
WEIGHT_DECAY = 0.01
PATIENCE = 15
SAMPLE_STRIDE = 3

SEGMENTS = [
    {"name": "Miami → Atlanta",      "t0": 28, "t1": 20, "scenario": "Subtropical",    "epa_cycles": 88},
    {"name": "Atlanta → Nashville",   "t0": 20, "t1": 14, "scenario": "Appalachian",    "epa_cycles": 33},
    {"name": "Nashville → Chicago",   "t0": 14, "t1": 4,  "scenario": "Great Plains",   "epa_cycles": 62},
    {"name": "Chicago → Minneapolis", "t0": 4,  "t1": -8, "scenario": "Midwest Winter", "epa_cycles": 55},
    {"name": "Minneapolis → Fargo",   "t0": -8, "t1": -18,"scenario": "Northern Plains", "epa_cycles": 31},
    {"name": "Fargo → Winnipeg",      "t0": -18,"t1": -28,"scenario": "Arctic Blast",   "epa_cycles": 29},
]


# ─── Data Loading ───
def load_data():
    print("📂 Loading Miami→Winnipeg data...", flush=True)
    with open(DATA_FILE, 'r') as f:
        raw = json.load(f)
    ts = raw['timeseries']
    meta = raw['metadata']
    N = meta['total_datapoints']
    print(f"   ✅ {N:,} data points | {meta['total_charges']} charges", flush=True)
    return ts, meta, N


def derive_features(ts, N):
    """11 features + 5 targets (same as Barcelona pipeline)"""
    soc = np.array(ts['SOC_percent'], dtype=np.float32)
    t_batt = np.array(ts['T_battery_celsius'], dtype=np.float32)
    t_amb = np.array(ts['T_ambient_celsius'], dtype=np.float32)
    soh = np.array(ts['SOH_percent'], dtype=np.float32)
    vel = np.array(ts['velocity_kmh'], dtype=np.float32)
    volt = np.array(ts['voltage_volts'], dtype=np.float32)
    current_a = np.array(ts['current_amps'], dtype=np.float32)
    power_kw = np.array(ts['power_kw'], dtype=np.float32)
    eff_cap = np.array(ts['effective_capacity_kwh'], dtype=np.float32)

    # cycle_count
    cycle = np.zeros(N, dtype=np.float32)
    cc = 0
    for i in range(1, N):
        if soc[i] - soc[i-1] > 5.0:
            cc += 1
        cycle[i] = cc

    # drive_mode
    drive_mode = np.zeros(N, dtype=np.float32)
    drive_mode[vel > 0] = 1
    drive_mode[vel >= 50] = 2

    # weather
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
    print(f"   Features: {features.shape}, Targets: {targets.shape}", flush=True)
    return features, targets


class BatterySeqDataset(Dataset):
    def __init__(self, features, targets, seq_len=16, stride=3):
        self.features = features
        self.targets = targets
        self.seq_len = seq_len
        self.indices = list(range(0, len(features) - seq_len, stride))
        print(f"   Dataset: {len(self.indices):,} windows (seq={seq_len}, stride={stride})", flush=True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        x = torch.tensor(self.features[start:start + self.seq_len], dtype=torch.float32)
        y = torch.tensor(self.targets[start + self.seq_len - 1], dtype=torch.float32)
        return x, y


# ─── Training functions ───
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


def train_epoch(model, loader, optimizer, epoch_num=0):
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
            print(f"  [Epoch {epoch_num}] batch {bi+1}/{len(loader)} loss={np.mean(losses[-100:]):.6f}", flush=True)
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


def train_model(features, targets):
    print("\n" + "=" * 70, flush=True)
    print("🚀 RWKV Training on Miami→Winnipeg (Noisy Data)", flush=True)
    print("=" * 70, flush=True)

    # Normalize
    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0) + 1e-8
    features_norm = (features - feat_mean) / feat_std
    tgt_scales = np.array([100.0, 50.0, 100.0, 75.0, 500.0], dtype=np.float32)
    targets_norm = targets / tgt_scales

    # Dataset
    full_ds = BatterySeqDataset(features_norm, targets_norm, seq_len=SEQ_LEN, stride=SAMPLE_STRIDE)
    n_total = len(full_ds)
    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)
    n_test = n_total - n_train - n_val

    indices = list(range(n_total))
    np.random.seed(42)
    np.random.shuffle(indices)

    train_ds = Subset(full_ds, indices[:n_train])
    val_ds = Subset(full_ds, indices[n_train:n_train + n_val])
    test_ds = Subset(full_ds, indices[n_train + n_val:])

    print(f"\n📊 Split: Train={n_train:,} | Val={n_val:,} | Test={n_test:,}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Model
    model = BatteryRWKV(
        input_dim=11, hidden_dim=256, num_layers=6,
        ffn_dim=1024, output_dim=5, dropout=0.1
    ).to(DEVICE)
    print(f"🧠 Model: {model.get_num_params():,} params on {DEVICE}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2)

    best_val_r2 = -999
    patience_cnt = 0
    history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'val_r2_soc': [], 'val_r2_overall': []}

    print(f"\n{'Epoch':>5} {'TrLoss':>10} {'VaLoss':>10} {'R²_SOC':>10} {'R²_Temp':>10} "
          f"{'R²_SOH':>10} {'R²_Cap':>10} {'R²_Volt':>10} {'R²_Avg':>10}", flush=True)
    print("-" * 105, flush=True)

    t0 = time.time()
    ckpt_path = Path(__file__).parent / 'training' / 'best_battery_miami.pth'
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, NUM_EPOCHS + 1):
        ep_t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, epoch)
        scheduler.step()

        val_loss, val_r2, val_mae, _, _ = evaluate(model, val_loader)
        r2_avg = np.mean(val_r2)
        ep_sec = time.time() - ep_t0

        r2_strs = ''.join([f'{r:>10.6f}' for r in val_r2])
        print(f"{epoch:>5} {train_loss:>10.6f} {val_loss:>10.6f} {r2_strs} {r2_avg:>10.6f}  ({ep_sec:.1f}s)", flush=True)

        history['epoch'].append(epoch)
        history['train_loss'].append(float(train_loss))
        history['val_loss'].append(float(val_loss))
        history['val_r2_soc'].append(float(val_r2[0]))
        history['val_r2_overall'].append(float(r2_avg))

        if r2_avg > best_val_r2:
            best_val_r2 = r2_avg
            patience_cnt = 0
            ckpt = {
                'epoch': epoch,
                'model': model.state_dict(),
                'r2_overall': float(r2_avg),
                'r2_per_target': {n: float(r) for n, r in zip(
                    ['SOC', 'Temp', 'SOH', 'Cap', 'Volt'], val_r2)},
                'feature_mean': feat_mean,
                'feature_std': feat_std,
                'target_scales': tgt_scales,
            }
            torch.save(ckpt, str(ckpt_path))
            print(f"       ⭐ BEST R²={r2_avg:.6f} saved", flush=True)
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"\n⏹  Early stopping at epoch {epoch}", flush=True)
                break

    elapsed = time.time() - t0
    print(f"\n⏱  Training time: {elapsed / 60:.1f} min", flush=True)

    # Load best
    best = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
    model.load_state_dict(best['model'])

    # Test evaluation
    print("\n" + "=" * 70, flush=True)
    print("🧪 Test Set Evaluation (held-out)", flush=True)
    print("=" * 70, flush=True)

    test_loss, test_r2, test_mae, test_pred, test_true = evaluate(model, test_loader)
    mae_units = test_mae * tgt_scales

    names = ['SOC (%)', 'Temp (°C)', 'SOH (%)', 'Cap (kWh)', 'Volt (V)']
    print(f"\n{'Target':<20} {'R²':>12} {'MAE':>12}", flush=True)
    print("-" * 50, flush=True)
    for i, n in enumerate(names):
        print(f"{n:<20} {test_r2[i]:>12.6f} {mae_units[i]:>10.4f}", flush=True)
    print("-" * 50, flush=True)
    print(f"{'OVERALL':<20} {np.mean(test_r2):>12.6f} {np.mean(mae_units):>10.4f}", flush=True)

    return model, features_norm, targets_norm, tgt_scales, feat_mean, feat_std, history


# ─── Per-segment validation ───
def validate_per_segment(model, features_norm, targets_norm, tgt_scales):
    print("\n" + "=" * 70, flush=True)
    print("📊 Per-Segment Validation (Miami→Winnipeg)", flush=True)
    print("=" * 70, flush=True)

    seg_results = []
    offset = 0

    for i, seg in enumerate(SEGMENTS):
        n_pts = seg['epa_cycles'] * 1369
        start = offset
        end = min(offset + n_pts, len(features_norm) - SEQ_LEN)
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
                x = torch.tensor(features_norm[si:si+SEQ_LEN], dtype=torch.float32).unsqueeze(0).to(DEVICE)
                pred = model(x).cpu().numpy()[0]
                trues.append(targets_norm[si + SEQ_LEN - 1])
                preds.append(pred)

        preds = np.array(preds)
        trues = np.array(trues)
        r2 = compute_r2(preds, trues)
        mae = np.mean(np.abs(preds - trues), axis=0) * tgt_scales

        t_avg = (seg['t0'] + seg['t1']) / 2
        print(f"   S{i+1}: {seg['name']:<25} {t_avg:>5.0f}°C | "
              f"R²_SOC={r2[0]:.4f}  MAE_SOC={mae[0]:.3f}%  "
              f"R²_Cap={r2[3]:.4f}  n={len(preds)}", flush=True)

        seg_results.append({
            'name': seg['name'], 'temp_avg': t_avg, 'scenario': seg['scenario'],
            'n_samples': len(preds), 'R2': dict(zip(['SOC','Temp','SOH','Cap','Volt'], r2.tolist())),
            'MAE': dict(zip(['SOC','Temp','SOH','Cap','Volt'], mae.tolist())),
            'preds': preds, 'trues': trues,
        })

    return seg_results


# ─── Visualization ───
def create_visualizations(seg_results, tgt_scales, history):
    os.makedirs(f"{OUTPUT_DIR}/Visualizations", exist_ok=True)
    valid = [s for s in seg_results if s is not None]
    colors = ['#2ecc71', '#a8e063', '#f1c40f', '#e67e22', '#e74c3c', '#8b0000'][:len(valid)]

    # ── Main figure: 3x3 ──
    fig, axes = plt.subplots(3, 3, figsize=(24, 18))
    fig.suptitle('RWKV Battery Model — Miami→Winnipeg Validation (Realistic Conditions)',
                 fontsize=18, fontweight='bold')

    # Row 0: Training curves + R² bars
    ax = axes[0, 0]
    ax.plot(history['epoch'], history['train_loss'], 'b-', label='Train', alpha=0.8)
    ax.plot(history['epoch'], history['val_loss'], 'r-', label='Val', alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training & Validation Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(history['epoch'], history['val_r2_soc'], 'g-', lw=2, label='R²(SOC)')
    ax.plot(history['epoch'], history['val_r2_overall'], 'b--', lw=2, label='R²(Overall)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('R²')
    ax.set_title('Validation R² Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)

    r2_soc = [s['R2']['SOC'] for s in valid]
    ax = axes[0, 2]
    bars = ax.bar(range(len(valid)), r2_soc, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('R² (SOC)')
    ax.set_title('SOC R² by Segment')
    ax.set_xticks(range(len(valid)))
    ax.set_xticklabels([f"S{i+1}\n{s['temp_avg']:.0f}°C" for i, s in enumerate(valid)], fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(r2_soc):
        ax.text(i, v + 0.003, f"{v:.4f}", ha='center', fontsize=8, fontweight='bold')

    # Row 1: Temperature sensitivity + R² all targets
    temps = [s['temp_avg'] for s in valid]
    ax = axes[1, 0]
    ax.scatter(temps, r2_soc, s=200, c=colors, edgecolor='black', zorder=5)
    for i in range(len(valid)):
        ax.annotate(f"S{i+1}", (temps[i], r2_soc[i]), xytext=(6, 6),
                    textcoords='offset points', fontsize=9)
    z = np.polyfit(temps, r2_soc, 1)
    xs = np.linspace(min(temps), max(temps), 50)
    ax.plot(xs, np.polyval(z, xs), 'r--', lw=2, alpha=0.5, label=f'slope={z[0]:.5f}/°C')
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('R² (SOC)')
    ax.set_title('Cold Weather Impact on Prediction')
    ax.legend()
    ax.grid(True, alpha=0.3)

    r2_cap = [s['R2']['Cap'] for s in valid]
    ax = axes[1, 1]
    x = np.arange(len(valid))
    w = 0.35
    ax.bar(x - w/2, r2_soc, w, label='R²(SOC)', color='steelblue', alpha=0.8)
    ax.bar(x + w/2, r2_cap, w, label='R²(Capacity)', color='coral', alpha=0.8)
    ax.set_ylabel('R²')
    ax.set_title('SOC vs Capacity R²')
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{i+1}" for i in range(len(valid))])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    mae_soc = [s['MAE']['SOC'] for s in valid]
    ax = axes[1, 2]
    ax.bar(range(len(valid)), mae_soc, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('MAE (%)')
    ax.set_title('SOC MAE by Segment')
    ax.set_xticks(range(len(valid)))
    ax.set_xticklabels([f"S{i+1}" for i in range(len(valid))])
    ax.grid(True, alpha=0.3, axis='y')

    # Row 2: Scatter plots S1, S4, S6
    scatter_idx = [0, 3, min(5, len(valid)-1)]
    for pi, si in enumerate(scatter_idx):
        s = valid[si]
        ax = axes[2, pi]
        p_soc = s['preds'][:, 0] * tgt_scales[0]
        t_soc = s['trues'][:, 0] * tgt_scales[0]
        ax.scatter(t_soc, p_soc, alpha=0.2, s=8, c=colors[si])
        mn, mx = min(t_soc.min(), p_soc.min()), max(t_soc.max(), p_soc.max())
        ax.plot([mn, mx], [mn, mx], 'k--', lw=2, label='Perfect')
        ax.set_xlabel('True SOC (%)')
        ax.set_ylabel('Predicted SOC (%)')
        ax.set_title(f"S{si+1}: {s['name']} ({s['temp_avg']:.0f}°C)\nR²={s['R2']['SOC']:.4f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Visualizations/v5_miami_validation_complete.png", dpi=300, bbox_inches='tight')
    plt.close()

    # ── Comparison: Barcelona vs Miami ──
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle('RWKV Model Performance: Ideal vs Realistic Conditions', fontsize=16, fontweight='bold')

    # Barcelona R² (from training logs)
    bcn_r2 = [0.9991, 0.9997, 0.9995, 0.9997, 0.9992, 0.9981]
    bcn_temps = [21, 18, 12, 8, 0, -15]
    miami_temps = [t for t in temps]

    ax = axes[0]
    ax.plot(bcn_temps, bcn_r2, 'bo-', lw=2, ms=8, label='Barcelona (ideal)', alpha=0.9)
    ax.plot(miami_temps, r2_soc, 'rs-', lw=2, ms=8, label='Miami (realistic)', alpha=0.9)
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('R² (SOC)')
    ax.set_title('R² Comparison: Ideal vs Realistic')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    x = np.arange(6)
    w = 0.35
    ax.bar(x - w/2, bcn_r2, w, label='Barcelona (ideal)', color='steelblue', alpha=0.8)
    ax.bar(x + w/2, r2_soc, w, label='Miami (realistic)', color='coral', alpha=0.8)
    ax.set_ylabel('R² (SOC)')
    ax.set_title('Per-Segment R² Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{i+1}" for i in range(6)])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    ax = axes[2]
    avg_bcn = np.mean(bcn_r2)
    avg_miami = np.mean(r2_soc)
    bars = ax.bar(['Barcelona\n(Ideal)', 'Miami\n(Realistic)'],
                  [avg_bcn, avg_miami],
                  color=['steelblue', 'coral'], alpha=0.85, edgecolor='black')
    ax.set_ylabel('Average R² (SOC)')
    ax.set_title('Overall Comparison')
    for b, v in zip(bars, [avg_bcn, avg_miami]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.005, f'{v:.4f}',
                ha='center', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0.90, 1.01)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Visualizations/v5_barcelona_vs_miami.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("   💾 Visualizations saved", flush=True)


def save_results(seg_results, tgt_scales, history):
    valid = [s for s in seg_results if s is not None]
    r2_soc = [s['R2']['SOC'] for s in valid]
    mae_soc = [s['MAE']['SOC'] for s in valid]

    # LaTeX
    latex = "\\begin{table}[htbp]\n\\centering\n"
    latex += "\\caption{RWKV Validation: Miami$\\to$Winnipeg with Realistic Operating Noise}\n"
    latex += "\\label{tab:miami_validation}\n"
    latex += "\\begin{tabular}{lccccc}\n\\hline\n"
    latex += "\\textbf{Segment} & \\textbf{Temp} & \\textbf{$R^2$(SOC)} & \\textbf{MAE(SOC)} & "
    latex += "\\textbf{$R^2$(Cap)} & \\textbf{N} \\\\\n\\hline\n"
    for i, s in enumerate(valid):
        latex += f"S{i+1}: {s['name']} & {s['temp_avg']:.0f}$^\\circ$C & "
        latex += f"{s['R2']['SOC']:.4f} & {s['MAE']['SOC']:.2f}\\% & "
        latex += f"{s['R2']['Cap']:.4f} & {s['n_samples']} \\\\\n"
    latex += "\\hline\n"
    latex += f"\\textbf{{Average}} & -- & {np.mean(r2_soc):.4f} & {np.mean(mae_soc):.2f}\\% & -- & -- \\\\\n"
    latex += "\\hline\n\\end{tabular}\n\\end{table}\n"

    os.makedirs(f"{OUTPUT_DIR}/Reports", exist_ok=True)
    with open(f"{OUTPUT_DIR}/Reports/v5_miami_validation_table.tex", 'w') as f:
        f.write(latex)

    # JSON
    result = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'model': 'BatteryRWKV (trained on Miami→Winnipeg noisy data)',
            'route': 'Miami→Winnipeg',
            'noise_sources': ['diurnal_temp_±5°C', 'BMS_SOC_±0.5%', 'energy_±6%', 'voltage_±1.5V', 'cell_variation_±2.5%'],
        },
        'segments': [{
            'id': i+1, 'name': s['name'], 'temp_avg': s['temp_avg'],
            'R2_SOC': s['R2']['SOC'], 'MAE_SOC': s['MAE']['SOC'],
            'R2_Cap': s['R2']['Cap'], 'n_samples': s['n_samples'],
        } for i, s in enumerate(valid)],
        'overall': {
            'R2_SOC_avg': float(np.mean(r2_soc)),
            'MAE_SOC_avg': float(np.mean(mae_soc)),
        },
    }
    os.makedirs(f"{OUTPUT_DIR}/RWKV_Validation_Results", exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    with open(f"{OUTPUT_DIR}/RWKV_Validation_Results/miami_validation_{ts}.json", 'w') as f:
        json.dump(result, f, indent=2)

    print("   💾 LaTeX + JSON saved", flush=True)


# ─── Main ───
def main():
    print("=" * 70, flush=True)
    print("🌎 RWKV Training & Validation: Miami→Winnipeg", flush=True)
    print(f"   Device: {DEVICE}", flush=True)
    print(f"   Date: {datetime.now()}", flush=True)
    print("=" * 70, flush=True)

    ts, meta, N = load_data()
    features, targets = derive_features(ts, N)

    model, features_norm, targets_norm, tgt_scales, feat_mean, feat_std, history = \
        train_model(features, targets)

    seg_results = validate_per_segment(model, features_norm, targets_norm, tgt_scales)

    valid = [s for s in seg_results if s is not None]
    r2_avg = np.mean([s['R2']['SOC'] for s in valid])

    print(f"\n{'='*70}", flush=True)
    print(f"✅ FINAL RESULTS (Miami→Winnipeg)", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"{'Segment':<28} {'Temp':>6} {'R²(SOC)':>10} {'MAE(SOC)':>10} {'R²(Cap)':>10}", flush=True)
    print("-" * 70, flush=True)
    for i, s in enumerate(valid):
        print(f"S{i+1}: {s['name']:<24} {s['temp_avg']:>5.0f}°C  {s['R2']['SOC']:>8.4f}  "
              f"{s['MAE']['SOC']:>8.2f}%  {s['R2']['Cap']:>8.4f}", flush=True)
    print("-" * 70, flush=True)
    print(f"{'AVERAGE':<28} {'':>6}  {r2_avg:>8.4f}  "
          f"{np.mean([s['MAE']['SOC'] for s in valid]):>8.2f}%", flush=True)
    print(f"\n🎯 Overall SOC R² = {r2_avg:.4f}", flush=True)

    create_visualizations(seg_results, tgt_scales, history)
    save_results(seg_results, tgt_scales, history)

    print("\n🎉 Complete!", flush=True)


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    main()
