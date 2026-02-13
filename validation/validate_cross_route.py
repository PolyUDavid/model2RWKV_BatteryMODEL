#!/usr/bin/env python3
"""
Cross-Route Validation: Barcelona-trained RWKV on Miami Route
==============================================================
Tests the model trained on Barcelona->Kirkenes (Route 1) against
the independent Miami->Winnipeg (Route 2) dataset.

This provides cross-domain R² values for publication.

Author: NOK KO
Project: BatteryRWKV - Extreme Weather EV Range Prediction
"""

import json
import sys
import os
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).parent / 'models'))
from rwkv_battery import BatteryRWKV

# ─── Config ───
VALIDATION_DATA = "Paper_Based_DATA/EPA_Aligned_Dataset/miami_winnipeg_EPA_validation_latest.json"
MODEL_CKPT = "training/best_battery_v5.pth"
OUTPUT_DIR = "Paper_Based_DATA"
SEQ_LEN = 16

if torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
elif torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')


def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 1e-8 else 0.0


def load_model():
    print(f"🧠 Loading RWKV model from {MODEL_CKPT}...", flush=True)
    ckpt = torch.load(MODEL_CKPT, map_location=DEVICE, weights_only=False)

    model = BatteryRWKV(
        input_dim=11, hidden_dim=256, num_layers=6,
        ffn_dim=1024, output_dim=5, dropout=0.0  # no dropout at inference
    ).to(DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()

    feat_mean = ckpt['feature_mean']
    feat_std = ckpt['feature_std']
    tgt_scales = ckpt['target_scales']

    print(f"   ✅ Loaded (epoch {ckpt['epoch']}, R²={ckpt['r2_overall']:.4f})", flush=True)
    print(f"   Device: {DEVICE}", flush=True)
    return model, feat_mean, feat_std, tgt_scales


def load_validation_data():
    print(f"📂 Loading validation data...", flush=True)
    with open(VALIDATION_DATA, 'r') as f:
        raw = json.load(f)
    ts = raw['timeseries']
    meta = raw['metadata']
    N = meta['total_datapoints']
    print(f"   ✅ {N:,} points | Route: {meta['route']}", flush=True)
    return ts, meta, N


def derive_features(ts, N):
    """Same feature derivation as training — 11 features"""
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
    return features, targets


def validate_segment(model, features_norm, targets_norm, tgt_scales, start, end, seg_info, seg_idx):
    """Validate a single segment"""
    if end - start < SEQ_LEN + 100:
        return None

    # Sample windows
    indices = list(range(start, end - SEQ_LEN, 10))
    if len(indices) > 3000:
        np.random.seed(seg_idx * 100)
        indices = sorted(np.random.choice(indices, 3000, replace=False).tolist())

    preds, trues = [], []
    model.eval()
    with torch.no_grad():
        for si in indices:
            x = torch.tensor(features_norm[si:si+SEQ_LEN], dtype=torch.float32).unsqueeze(0).to(DEVICE)
            pred = model(x).cpu().numpy()[0]
            y = targets_norm[si + SEQ_LEN - 1]
            preds.append(pred)
            trues.append(y)

    preds = np.array(preds)
    trues = np.array(trues)

    # Compute R² per target
    target_names = ['SOC', 'Temp', 'SOH', 'Cap', 'Volt']
    r2 = {}
    mae = {}
    for i, name in enumerate(target_names):
        p = preds[:, i] * tgt_scales[i]
        t = trues[:, i] * tgt_scales[i]
        r2[name] = float(r_squared(t, p))
        mae[name] = float(np.mean(np.abs(p - t)))

    return {
        'name': seg_info['name'],
        'temp_avg': (seg_info.get('temp_start', seg_info.get('t0', 0)) + seg_info.get('temp_end', seg_info.get('t1', 0))) / 2,
        'scenario': seg_info['scenario'],
        'n_samples': len(preds),
        'R2': r2,
        'MAE': mae,
        'preds': preds,
        'trues': trues,
    }


def create_visualizations(seg_results, tgt_scales):
    """Paper-quality figures"""
    os.makedirs(f"{OUTPUT_DIR}/Visualizations", exist_ok=True)
    valid = [s for s in seg_results if s is not None]
    colors = ['#2ecc71', '#a8e063', '#f1c40f', '#e67e22', '#e74c3c', '#8b0000'][:len(valid)]

    # ── Main summary figure ──
    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    fig.suptitle('RWKV Cross-Route Validation: Train=Barcelona→Kirkenes, Test=Miami→Winnipeg',
                 fontsize=17, fontweight='bold')

    r2_soc = [s['R2']['SOC'] for s in valid]
    mae_soc = [s['MAE']['SOC'] for s in valid]
    temps = [s['temp_avg'] for s in valid]

    # (0,0) SOC R² bars
    ax = axes[0, 0]
    bars = ax.bar(range(len(valid)), r2_soc, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('R²')
    ax.set_title('SOC Prediction R² by Segment')
    ax.set_xticks(range(len(valid)))
    ax.set_xticklabels([f"S{i+1}\n{s['temp_avg']:.0f}°C" for i, s in enumerate(valid)], fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(r2_soc):
        ax.text(i, v + 0.002, f"{v:.4f}", ha='center', fontsize=8, fontweight='bold')

    # (0,1) Temperature vs R²
    ax = axes[0, 1]
    ax.scatter(temps, r2_soc, s=200, c=colors, edgecolor='black', zorder=5)
    for i in range(len(valid)):
        ax.annotate(f"S{i+1}", (temps[i], r2_soc[i]), xytext=(6, 6),
                    textcoords='offset points', fontsize=9)
    z = np.polyfit(temps, r2_soc, 1)
    xs = np.linspace(min(temps), max(temps), 50)
    ax.plot(xs, np.polyval(z, xs), 'r--', lw=2, alpha=0.5, label=f'slope={z[0]:.5f}')
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('R²')
    ax.set_title('Temperature Sensitivity')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (0,2) MAE bars
    ax = axes[0, 2]
    ax.bar(range(len(valid)), mae_soc, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('MAE (%)')
    ax.set_title('SOC MAE by Segment')
    ax.set_xticks(range(len(valid)))
    ax.set_xticklabels([f"S{i+1}" for i in range(len(valid))])
    ax.grid(True, alpha=0.3, axis='y')

    # (1,0-1-2) Scatter plots for S1, S4, S6
    scatter_segs = [0, 3, len(valid)-1]
    for plot_i, si in enumerate(scatter_segs):
        s = valid[si]
        ax = axes[1, plot_i]
        p_soc = s['preds'][:, 0] * tgt_scales[0]
        t_soc = s['trues'][:, 0] * tgt_scales[0]
        ax.scatter(t_soc, p_soc, alpha=0.2, s=8, c=colors[si])
        mn, mx = min(t_soc.min(), p_soc.min()), max(t_soc.max(), p_soc.max())
        ax.plot([mn, mx], [mn, mx], 'k--', lw=2, label='Perfect')
        ax.set_xlabel('True SOC (%)')
        ax.set_ylabel('Predicted SOC (%)')
        ax.set_title(f"S{si+1}: {s['name']} ({s['temp_avg']:.0f}°C)\nR²={s['R2']['SOC']:.4f}, MAE={s['MAE']['SOC']:.2f}%")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Visualizations/v5_cross_route_validation.png", dpi=300, bbox_inches='tight')
    plt.close()

    # ── 6-panel scatter ──
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('SOC Prediction: Ground Truth vs RWKV (Miami→Winnipeg)', fontsize=18, fontweight='bold')
    for i, (s, ax) in enumerate(zip(valid, axes.flat)):
        p_soc = s['preds'][:, 0] * tgt_scales[0]
        t_soc = s['trues'][:, 0] * tgt_scales[0]
        ax.scatter(t_soc, p_soc, alpha=0.2, s=8, c=colors[i])
        mn, mx = min(t_soc.min(), p_soc.min()), max(t_soc.max(), p_soc.max())
        ax.plot([mn, mx], [mn, mx], 'k--', lw=2)
        ax.set_xlabel('True SOC (%)')
        ax.set_ylabel('Predicted SOC (%)')
        ax.set_title(f"S{i+1}: {s['name']} ({s['temp_avg']:.0f}°C)\nR²={s['R2']['SOC']:.4f}")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/Visualizations/v5_cross_route_scatter_all.png", dpi=300, bbox_inches='tight')
    plt.close()

    print("   💾 Visualizations saved", flush=True)


def save_latex_and_json(seg_results, tgt_scales):
    valid = [s for s in seg_results if s is not None]
    ts_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # LaTeX
    latex = "\\begin{table}[htbp]\n\\centering\n"
    latex += "\\caption{Cross-Route Validation: RWKV trained on Barcelona$\\to$Kirkenes, tested on Miami$\\to$Winnipeg}\n"
    latex += "\\label{tab:cross_route}\n"
    latex += "\\begin{tabular}{lcccccc}\n\\hline\n"
    latex += "\\textbf{Segment} & \\textbf{Temp} & \\textbf{$R^2$(SOC)} & \\textbf{MAE(SOC)} & "
    latex += "\\textbf{$R^2$(Cap)} & \\textbf{$R^2$(Temp)} & \\textbf{N} \\\\\n\\hline\n"

    for i, s in enumerate(valid):
        latex += f"S{i+1}: {s['name']} & {s['temp_avg']:.0f}$^\\circ$C & "
        latex += f"{s['R2']['SOC']:.4f} & {s['MAE']['SOC']:.2f}\\% & "
        latex += f"{s['R2']['Cap']:.4f} & {s['R2']['Temp']:.4f} & {s['n_samples']} \\\\\n"

    avg_r2 = np.mean([s['R2']['SOC'] for s in valid])
    avg_mae = np.mean([s['MAE']['SOC'] for s in valid])
    latex += "\\hline\n"
    latex += f"\\textbf{{Average}} & -- & {avg_r2:.4f} & {avg_mae:.2f}\\% & -- & -- & -- \\\\\n"
    latex += "\\hline\n\\end{tabular}\n\\end{table}\n"

    os.makedirs(f"{OUTPUT_DIR}/Reports", exist_ok=True)
    with open(f"{OUTPUT_DIR}/Reports/v5_cross_route_table.tex", 'w') as f:
        f.write(latex)

    # JSON
    result = {
        'metadata': {
            'date': datetime.now().isoformat(),
            'model': 'BatteryRWKV v5 (trained Barcelona→Kirkenes)',
            'validation_route': 'Miami→Winnipeg',
            'purpose': 'Cross-route independent validation',
        },
        'segments': [{
            'id': i+1, 'name': s['name'], 'temp_avg': s['temp_avg'],
            'scenario': s['scenario'], 'n_samples': s['n_samples'],
            'R2': s['R2'], 'MAE': s['MAE'],
        } for i, s in enumerate(valid)],
        'overall': {
            'R2_SOC_avg': float(avg_r2),
            'MAE_SOC_avg': float(avg_mae),
        }
    }
    os.makedirs(f"{OUTPUT_DIR}/RWKV_Validation_Results", exist_ok=True)
    with open(f"{OUTPUT_DIR}/RWKV_Validation_Results/cross_route_{ts_stamp}.json", 'w') as f:
        json.dump(result, f, indent=2)

    print("   💾 LaTeX + JSON saved", flush=True)


def main():
    print("=" * 70, flush=True)
    print("🧪 Cross-Route Validation: Barcelona-trained RWKV → Miami Route", flush=True)
    print(f"   Device: {DEVICE}", flush=True)
    print("=" * 70, flush=True)

    # Load model and data
    model, feat_mean, feat_std, tgt_scales = load_model()
    ts, meta, N = load_validation_data()

    # Convert features
    print("🔧 Deriving features...", flush=True)
    features, targets = derive_features(ts, N)
    features_norm = (features - feat_mean) / feat_std
    targets_norm = targets / tgt_scales

    # Segment boundaries
    segments = meta['segments']
    seg_ids = np.array(ts['segment_id'][:-1])  # -1 to match features

    # Validate per segment
    print("\n📊 Per-Segment Validation:", flush=True)
    seg_results = []
    for i, seg in enumerate(segments):
        mask = np.where(seg_ids == (i + 1))[0]
        if len(mask) == 0:
            seg_results.append(None)
            continue
        start, end = mask[0], mask[-1] + 1

        result = validate_segment(model, features_norm, targets_norm, tgt_scales,
                                  start, end, seg, i)
        seg_results.append(result)

        if result:
            print(f"   S{i+1}: {seg['name']:<25} {result['temp_avg']:>5.0f}°C | "
                  f"R²_SOC={result['R2']['SOC']:.4f}  MAE={result['MAE']['SOC']:.2f}%  "
                  f"R²_Cap={result['R2']['Cap']:.4f}  n={result['n_samples']}", flush=True)

    # Summary
    valid = [s for s in seg_results if s is not None]
    avg_r2 = np.mean([s['R2']['SOC'] for s in valid])
    avg_mae = np.mean([s['MAE']['SOC'] for s in valid])

    print(f"\n{'='*70}", flush=True)
    print(f"✅ CROSS-ROUTE VALIDATION RESULTS", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"   Training route:    Barcelona → Kirkenes (Europe, 22→-25°C)", flush=True)
    print(f"   Validation route:  Miami → Winnipeg (North America, 28→-28°C)", flush=True)
    print(f"\n{'Segment':<28} {'Temp':>6} {'R²(SOC)':>10} {'MAE(SOC)':>10} {'R²(Cap)':>10}", flush=True)
    print("-" * 70, flush=True)
    for i, s in enumerate(valid):
        print(f"S{i+1}: {s['name']:<24} {s['temp_avg']:>5.0f}°C  {s['R2']['SOC']:>8.4f}  "
              f"{s['MAE']['SOC']:>8.2f}%  {s['R2']['Cap']:>8.4f}", flush=True)
    print("-" * 70, flush=True)
    print(f"{'AVERAGE':<28} {'':>6}  {avg_r2:>8.4f}  {avg_mae:>8.2f}%", flush=True)
    print(f"\n🎯 Overall SOC R² = {avg_r2:.4f}", flush=True)

    # Visualizations
    print("\n📊 Creating visualizations...", flush=True)
    create_visualizations(seg_results, tgt_scales)
    save_latex_and_json(seg_results, tgt_scales)

    print("\n🎉 Cross-route validation complete!", flush=True)


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    main()
