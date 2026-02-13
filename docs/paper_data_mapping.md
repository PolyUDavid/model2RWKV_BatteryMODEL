# Paper Data Mapping: Tables → Data Files

**Author: NOK KO**

This document maps every table and figure in the BatteryRWKV paper to its
corresponding data file and code in this repository, ensuring 100% traceability.

---

## Table I: Per-Segment Validation Results (Both Routes)

**Source File:** `validation/results/consolidated_all_results.json`

### Route 1: Barcelona → Kirkenes

| Paper Column | JSON Path | Example |
|-------------|-----------|---------|
| Segment Name | `route1_barcelona.segments[i].name` | "Barcelona → Lyon" |
| Temperature | `route1_barcelona.segments[i].temp` | 21 |
| R²(SOC) | `route1_barcelona.segments[i].r2_soc` | 0.9991 |
| MAE(SOC) | `route1_barcelona.segments[i].mae_soc` | 0.439 |

### Route 2: Miami → Winnipeg

| Paper Column | JSON Path | Example |
|-------------|-----------|---------|
| Segment Name | `route2_miami.segments[i].name` | "Miami → Atlanta" |
| Temperature | `route2_miami.segments[i].temp` | 24 |
| R²(SOC) | `route2_miami.segments[i].r2_soc` | 0.9980 |
| MAE(SOC) | `route2_miami.segments[i].mae_soc` | 0.826 |

---

## Table II: Cross-Route Validation (2×2 Matrix)

### BCN → MIA Direction
**Source File:** `validation/results/cross_route_bcn_on_miami.json`
- Overall R²(SOC): 0.9839
- Per-segment data in `segments[]` array

### MIA → BCN Direction
**Source File:** `validation/results/cross_route_miami_on_barcelona.json`
- Overall R²(SOC): 0.9464
- Per-segment data in `segments[]` array

### Same-Route Baselines
**Source File:** `validation/results/consolidated_all_results.json`
- BCN→BCN: `route1_barcelona.overall_r2_soc` = 0.9992
- MIA→MIA: `route2_miami.overall_r2_soc` = 0.9981

---

## Table III: Ablation Study

**Source File:** `validation/results/ablation_study.json`

| Paper Column | JSON Path | Example |
|-------------|-----------|---------|
| Configuration | `results[i].config` | "Base (S16,H256,D0.1)" |
| R²(SOC) | `results[i].r2_soc` | 0.9982 |
| R²(Temp) | `results[i].r2_temp` | 0.9995 |
| R²(Cap) | `results[i].r2_cap` | 0.9962 |
| R²(Volt) | `results[i].r2_volt` | 0.9931 |
| MAE(SOC) | `results[i].mae_soc` | 0.718 |
| Parameters | `results[i].n_params` | 5134085 |

---

## Paper Figures → Visualization Files

| Figure | File | Description |
|--------|------|-------------|
| Fig. 3 (Route 1 warm/cold) | `visualization/figures/B1_barcelona_warm_vs_cold.png` | Barcelona route temperature comparison |
| Fig. 4 (Route 2 warm/cold) | `visualization/figures/B2_miami_warm_vs_cold.png` | Miami route temperature comparison |
| Fig. 5 (Cross-route) | `visualization/figures/B3_cross_route_comparison.png` | Cross-route overlay |
| Fig. 6 (Temperature analysis) | `visualization/figures/C1_temperature_systematic_analysis.png` | Systematic temperature effect |
| Fig. 7 (Architecture) | `visualization/figures/C2_rwkv_backbone_architecture.png` | RWKV backbone diagram |
| Fig. 8 (Data annotation) | `visualization/figures/C3_data_annotation_miami.png` | Miami route data annotation |
| Fig. 9 (Ablation) | `visualization/figures/D1_ablation_study.png` | Ablation study bar chart |
| Fig. 10 (Summary) | `visualization/figures/D2_final_comparison_table.png` | Final comparison table |

---

## Model Checkpoints → Training Scripts

| Checkpoint | Training Script | Route |
|-----------|----------------|-------|
| `training/checkpoints/best_battery_v5.pth` | `training/train_barcelona.py` | Route 1 (BCN→KIR) |
| `training/checkpoints/best_battery_miami.pth` | `training/train_miami.py` | Route 2 (MIA→WPG) |
| `training/checkpoints/best_battery_cross_route.pth` | `training/train_cross_route.py` | BCN→MIA cross-route |
| `training/checkpoints/best_battery_reverse_cross_route.pth` | `training/train_reverse_cross_route.py` | MIA→BCN cross-route |

---

## Dataset Files → Generation Scripts

| Dataset | Generator | Data Points | Notes |
|---------|-----------|-------------|-------|
| `data/datasets/barcelona_arctic_EPA_aligned.json` | `data/generators/generate_barcelona_data.py` | 397,300 | Clean simulation |
| `data/datasets/miami_winnipeg_EPA_aligned.json` | `data/generators/generate_miami_data.py` | 407,962 | 5 noise sources |

---

## Model Parameters (Paper Section III.A)

**Source:** `models/rwkv_battery.py`

| Parameter | Value | Location in Code |
|-----------|-------|-----------------|
| Input dimension | 8 | `BatteryRWKV.__init__` input_dim |
| Hidden dimension | 256 | `BatteryRWKV.__init__` hidden_dim |
| Number of layers | 6 | `BatteryRWKV.__init__` n_layers |
| Output dimension | 5 | `BatteryRWKV.__init__` output_dim |
| Dropout | 0.1 | `BatteryRWKV.__init__` dropout |
| Total parameters | 5,134,085 | Computed from architecture |

### Parameter Breakdown

- Embedding (input projection): 8 × 256 = 2,048
- Per RWKV Block: ~854,000 (Time-Mixing + Channel-Mixing + LayerNorm)
- 6 blocks: ~5,124,000
- Output head: 256 × 5 = 1,280
- Biases and norms: ~6,757
- **Total: 5,134,085**
