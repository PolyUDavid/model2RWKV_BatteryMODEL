#!/usr/bin/env python3
"""
Reverse Cross-Route Validation: Miami-trained RWKV on Barcelona Route
======================================================================
Tests the model trained on Miami->Winnipeg (Route 2) against
the Barcelona->Kirkenes (Route 1) dataset.

Completes the 2x2 cross-validation matrix for the paper.
Mirrors validate_cross_route.py but in the reverse direction.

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

sys.path.append(str(Path(__file__).parent / 'models'))
from rwkv_battery import BatteryRWKV

# ─── Config ───
VALIDATION_DATA = "Paper_Based_DATA/EPA_Aligned_Dataset/barcelona_arctic_EPA_aligned_latest.json"
MODEL_CKPT = "training/best_battery_miami.pth"
OUTPUT_DIR = "Paper_Based_DATA/RWKV_Validation_Results"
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


# ═══════════════════════════════════════
# 1. Load Miami-trained model
# ═══════════════════════════════════════
def load_model():
    print(f"🧠 Loading Miami-trained RWKV from {MODEL_CKPT} ...", flush=True)
    ckpt = torch.load(MODEL_CKPT, map_location=DEVICE, weights_only=False)

    model = BatteryRWKV(
        input_dim=11, hidden_dim=256, num_layers=6,
        ffn_dim=1024, output_dim=5, dropout=0.0
    ).to(DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()

    feat_mean = ckpt['feature_mean']   # np (11,)
    feat_std  = ckpt['feature_std']    # np (11,)
    tgt_scales = ckpt['target_scales'] # np (5,): [100, 50, 100, 75, 500]

    print(f"   ✅ Loaded (epoch {ckpt['epoch']}, train R²={ckpt['r2_overall']:.4f})", flush=True)
    print(f"   Device: {DEVICE}", flush=True)
    return model, feat_mean, feat_std, tgt_scales


# ═══════════════════════════════════════
# 2. Load Barcelona data
# ═══════════════════════════════════════
def load_data():
    print(f"📂 Loading Barcelona validation data ...", flush=True)
    with open(VALIDATION_DATA, 'r') as f:
        raw = json.load(f)
    ts   = raw['timeseries']
    meta = raw['metadata']
    N    = meta['total_datapoints']
    print(f"   ✅ {N:,} points | {meta.get('journey','?')}", flush=True)
    print(f"   Temperature: {meta['temperature_range']}", flush=True)
    return ts, meta, N


# ═══════════════════════════════════════
# 3. Derive features  (MUST match Miami training order!)
#    [soc, t_batt, current_a, volt, t_amb,
#     cycle, soh, power_kw, time_step, drive_mode, weather]
# ═══════════════════════════════════════
def derive_features_and_targets(ts, N):
    soc       = np.array(ts['SOC_percent'],            dtype=np.float32)
    t_batt    = np.array(ts['T_battery_celsius'],      dtype=np.float32)
    t_amb     = np.array(ts['T_ambient_celsius'],      dtype=np.float32)
    soh       = np.array(ts['SOH_percent'],            dtype=np.float32)
    vel       = np.array(ts['velocity_kmh'],           dtype=np.float32)
    volt      = np.array(ts['voltage_volts'],          dtype=np.float32)
    current_a = np.array(ts['current_amps'],           dtype=np.float32)
    power_kw  = np.array(ts['power_kw'],               dtype=np.float32)
    eff_cap   = np.array(ts['effective_capacity_kwh'],  dtype=np.float32)

    # cycle_count  (same logic as training scripts)
    cycle = np.zeros(N, dtype=np.float32)
    cc = 0
    for i in range(1, N):
        if soc[i] - soc[i-1] > 5.0:
            cc += 1
        cycle[i] = cc

    # drive_mode
    drive_mode = np.zeros(N, dtype=np.float32)
    drive_mode[vel > 0]  = 1
    drive_mode[vel >= 50] = 2

    # weather code
    weather = np.zeros(N, dtype=np.float32)
    weather[(t_amb >= 5) & (t_amb < 15)] = 1
    weather[(t_amb >= -5) & (t_amb < 5)] = 2
    weather[t_amb < -5] = 3

    # time_step (constant 1)
    time_step = np.ones(N, dtype=np.float32)

    # ── Features (N, 11) — EXACT same order as Miami training ──
    features = np.stack([
        soc, t_batt, current_a, volt, t_amb,
        cycle, soh, power_kw, time_step, drive_mode, weather
    ], axis=1)

    # ── Targets (N, 5) ──
    remaining_cap = eff_cap * soc / 100.0
    targets = np.stack([
        np.roll(soc, -1),
        np.roll(t_batt, -1),
        np.roll(soh, -1),
        remaining_cap,
        np.roll(volt, -1),
    ], axis=1)

    # drop last row (roll artefact)
    features = features[:-1]
    targets  = targets[:-1]

    print(f"   Features: {features.shape}, Targets: {targets.shape}", flush=True)
    return features, targets


# ═══════════════════════════════════════
# 4. Per-segment validation  (sampled windows, same as validate_on_new_route)
# ═══════════════════════════════════════
def validate_segment(model, feat_norm, tgt_norm, tgt_scales, start, end, seg_info, seg_idx):
    if end - start < SEQ_LEN + 100:
        return None

    # Sample sliding-window indices (every 10 steps, cap 3000)
    indices = list(range(start, end - SEQ_LEN, 10))
    if len(indices) > 3000:
        np.random.seed(seg_idx * 100)
        indices = sorted(np.random.choice(indices, 3000, replace=False).tolist())

    preds, trues = [], []
    model.eval()
    with torch.no_grad():
        for si in indices:
            x = torch.tensor(feat_norm[si:si+SEQ_LEN],
                             dtype=torch.float32).unsqueeze(0).to(DEVICE)
            pred = model(x).cpu().numpy()[0]
            y    = tgt_norm[si + SEQ_LEN - 1]
            preds.append(pred)
            trues.append(y)

    preds = np.array(preds)
    trues = np.array(trues)

    target_names = ['SOC', 'Temp', 'SOH', 'Cap', 'Volt']
    r2  = {}
    mae = {}
    for i, name in enumerate(target_names):
        p = preds[:, i] * tgt_scales[i]
        t = trues[:, i] * tgt_scales[i]
        r2[name]  = float(r_squared(t, p))
        mae[name] = float(np.mean(np.abs(p - t)))

    return {
        'name':      seg_info['name'],
        'temp_start': seg_info.get('temp_start', seg_info.get('t0', 0)),
        'temp_end':   seg_info.get('temp_end',   seg_info.get('t1', 0)),
        'scenario':   seg_info.get('scenario', 'Unknown'),
        'n_samples':  len(preds),
        'R2':  r2,
        'MAE': mae,
        'preds': preds,
        'trues': trues,
    }


# ═══════════════════════════════════════
# 5. Visualization
# ═══════════════════════════════════════
def create_visualizations(seg_results, tgt_scales):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    valid = [s for s in seg_results if s is not None]
    if not valid:
        print("⚠️  No valid segments for visualization", flush=True)
        return
    colors = ['#2ecc71', '#a8e063', '#f1c40f', '#e67e22', '#e74c3c', '#8b0000'][:len(valid)]

    fig, axes = plt.subplots(2, 3, figsize=(22, 13))
    fig.suptitle('Reverse Cross-Route: Train=Miami→Winnipeg, Test=Barcelona→Kirkenes',
                 fontsize=17, fontweight='bold')

    r2_soc  = [s['R2']['SOC']  for s in valid]
    mae_soc = [s['MAE']['SOC'] for s in valid]
    temps   = [(s['temp_start']+s['temp_end'])/2 for s in valid]

    # R² bar chart
    ax = axes[0, 0]
    ax.bar(range(len(valid)), r2_soc, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('R²')
    ax.set_title('SOC R² by Segment')
    ax.set_xticks(range(len(valid)))
    ax.set_xticklabels([f"S{i+1}\n{t:.0f}°C" for i, t in enumerate(temps)], fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(r2_soc):
        ax.text(i, v + 0.002, f"{v:.4f}", ha='center', fontsize=8, fontweight='bold')

    # Temperature sensitivity
    ax = axes[0, 1]
    ax.scatter(temps, r2_soc, s=200, c=colors, edgecolor='black', zorder=5)
    for i in range(len(valid)):
        ax.annotate(f"S{i+1}", (temps[i], r2_soc[i]), xytext=(6, 6),
                    textcoords='offset points', fontsize=9)
    if len(temps) >= 2:
        z = np.polyfit(temps, r2_soc, 1)
        xs = np.linspace(min(temps), max(temps), 50)
        ax.plot(xs, np.polyval(z, xs), 'r--', lw=2, alpha=0.5, label=f'slope={z[0]:.5f}')
    ax.set_xlabel('Temperature (°C)')
    ax.set_ylabel('R²')
    ax.set_title('Temperature Sensitivity')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # MAE bar chart
    ax = axes[0, 2]
    ax.bar(range(len(valid)), mae_soc, color=colors, alpha=0.85, edgecolor='black')
    ax.set_ylabel('MAE (%)')
    ax.set_title('SOC MAE by Segment')
    ax.set_xticks(range(len(valid)))
    ax.set_xticklabels([f"S{i+1}" for i in range(len(valid))])
    ax.grid(True, alpha=0.3, axis='y')

    # Scatter plots for S1, mid, S6
    scatter_segs = [0, min(3, len(valid)-1), len(valid)-1]
    scatter_segs = list(dict.fromkeys(scatter_segs))  # unique, preserve order
    for plot_i, si in enumerate(scatter_segs):
        if plot_i >= 3:
            break
        s = valid[si]
        ax = axes[1, plot_i]
        p_soc = s['preds'][:, 0] * tgt_scales[0]
        t_soc = s['trues'][:, 0] * tgt_scales[0]
        ax.scatter(t_soc, p_soc, alpha=0.2, s=8, c=colors[si])
        mn, mx = min(t_soc.min(), p_soc.min()), max(t_soc.max(), p_soc.max())
        ax.plot([mn, mx], [mn, mx], 'k--', lw=2, label='Perfect')
        ax.set_xlabel('True SOC (%)')
        ax.set_ylabel('Predicted SOC (%)')
        t_avg = (s['temp_start']+s['temp_end'])/2
        ax.set_title(f"S{si+1}: {s['name']} ({t_avg:.0f}°C)\n"
                     f"R²={s['R2']['SOC']:.4f}, MAE={s['MAE']['SOC']:.2f}%")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # hide unused subplots
    for j in range(len(scatter_segs), 3):
        axes[1, j].set_visible(False)

    plt.tight_layout()
    outfile = os.path.join(OUTPUT_DIR, 'cross_route_miami_on_barcelona.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✅ Visualization saved: {outfile}", flush=True)


# ═══════════════════════════════════════
# 6. Save results JSON
# ═══════════════════════════════════════
def save_results(seg_results, tgt_scales):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    valid = [s for s in seg_results if s is not None]

    r2_soc_list  = [s['R2']['SOC']  for s in valid]
    mae_soc_list = [s['MAE']['SOC'] for s in valid]

    overall_r2_soc  = float(np.mean(r2_soc_list))
    overall_mae_soc = float(np.mean(mae_soc_list))

    results = {
        'date':  datetime.now().isoformat(),
        'experiment': 'Reverse Cross-Route Validation',
        'train_route': 'Miami → Winnipeg (noisy, 5 noise sources)',
        'test_route':  'Barcelona → Kirkenes (clean)',
        'model_file':  MODEL_CKPT,
        'device': str(DEVICE),
        'overall': {
            'r2_soc':  overall_r2_soc,
            'mae_soc': overall_mae_soc,
        },
        'segments': [],
    }

    for s in valid:
        t_avg = (s['temp_start'] + s['temp_end']) / 2
        results['segments'].append({
            'id':   valid.index(s) + 1,
            'name': s['name'],
            'temp_avg': round(t_avg, 1),
            'scenario': s['scenario'],
            'n_samples': s['n_samples'],
            'r2_soc':  round(s['R2']['SOC'],  6),
            'mae_soc': round(s['MAE']['SOC'], 4),
            'r2_temp': round(s['R2']['Temp'], 6),
            'r2_cap':  round(s['R2']['Cap'],  6),
            'r2_volt': round(s['R2']['Volt'], 6),
        })

    outfile = os.path.join(OUTPUT_DIR, 'cross_route_miami_on_barcelona.json')
    with open(outfile, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Results saved → {outfile}", flush=True)

    # Also print summary table
    print("\n" + "═" * 70)
    print("📋 Summary: Miami Model → Barcelona Data")
    print("═" * 70)
    print(f"{'Seg':<4} {'Name':<28} {'Temp(°C)':<10} {'R²(SOC)':<10} {'MAE(%)':<10}")
    print("-" * 70)
    for s in results['segments']:
        print(f"S{s['id']:<3} {s['name']:<28} {s['temp_avg']:<10.0f} "
              f"{s['r2_soc']:<10.4f} {s['mae_soc']:<10.3f}")
    print("-" * 70)
    print(f"{'AVG':<4} {'':28} {'':10} {overall_r2_soc:<10.4f} {overall_mae_soc:<10.3f}")
    print("═" * 70)

    return results


# ═══════════════════════════════════════
# MAIN
# ═══════════════════════════════════════
def main():
    print("=" * 80, flush=True)
    print("🔄 REVERSE CROSS-ROUTE VALIDATION", flush=True)
    print("   Train: Miami → Winnipeg  (noisy, 5 noise sources)", flush=True)
    print("   Test:  Barcelona → Kirkenes  (clean EPA-aligned)", flush=True)
    print("=" * 80, flush=True)

    # 1. Load model
    model, feat_mean, feat_std, tgt_scales = load_model()

    # 2. Load data
    ts, meta, N = load_data()

    # 3. Derive features + targets  (same pipeline as Miami training)
    features, targets = derive_features_and_targets(ts, N)

    # 4. Normalize
    feat_norm = (features - feat_mean) / feat_std
    tgt_norm  = targets / tgt_scales
    print(f"   Normalized features & targets", flush=True)

    # 5. Per-segment validation
    segments = meta['segments']
    print(f"\n📍 {len(segments)} segments to validate:", flush=True)

    # Compute cumulative sample counts per segment (using epa_cycles)
    cycle_len = 1370   # UDDS cycle length in seconds
    seg_boundaries = []
    cum = 0
    for seg in segments:
        n_cycles = seg.get('epa_cycles', 50)
        seg_start = cum
        cum += n_cycles * cycle_len
        seg_end = min(cum, len(feat_norm))
        seg_boundaries.append((seg_start, seg_end))
        print(f"   {seg['name']}: idx {seg_start:,} → {seg_end:,} "
              f"({seg_end-seg_start:,} pts, {seg.get('temp_start','?')}→{seg.get('temp_end','?')}°C)",
              flush=True)

    seg_results = []
    for i, (seg, (s, e)) in enumerate(zip(segments, seg_boundaries)):
        print(f"\n🔬 Validating S{i+1}: {seg['name']} ...", flush=True)
        result = validate_segment(model, feat_norm, tgt_norm, tgt_scales, s, e, seg, i)
        if result:
            t_avg = (result['temp_start'] + result['temp_end']) / 2
            print(f"   ✅ R²(SOC)={result['R2']['SOC']:.4f}, "
                  f"MAE(SOC)={result['MAE']['SOC']:.3f}%, "
                  f"T_avg={t_avg:.0f}°C, n={result['n_samples']}", flush=True)
        else:
            print(f"   ⚠️  Segment too short, skipped", flush=True)
        seg_results.append(result)

    # 6. Save & visualize
    results = save_results(seg_results, tgt_scales)
    create_visualizations(seg_results, tgt_scales)

    valid = [s for s in seg_results if s is not None]
    overall_r2 = np.mean([s['R2']['SOC'] for s in valid])
    print(f"\n{'=' * 80}", flush=True)
    print(f"✅ Reverse cross-route validation COMPLETE!", flush=True)
    print(f"   Miami model → Barcelona data: Overall R²(SOC) = {overall_r2:.4f}", flush=True)
    print(f"{'=' * 80}", flush=True)


if __name__ == '__main__':
    main()
