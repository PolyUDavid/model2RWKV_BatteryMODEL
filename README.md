# BatteryRWKV: Extreme Weather EV Range Prediction (Model 2)

**Author: NOK KO**

## Overview

BatteryRWKV is a deep learning model for predicting electric vehicle battery state and remaining range under extreme weather conditions. The model uses RWKV (Receptance Weighted Key Value) architecture — a novel approach that combines the efficiency of RNNs with the parallel training capability of Transformers — to simultaneously predict 5 battery state variables in real time.

This project addresses **range anxiety**, the primary barrier to EV adoption in regions with extreme temperature variations (-28°C to +28°C).

## Key Results

| Metric | Route 1 (BCN→KIR) | Route 2 (MIA→WPG) | Cross-Route (BCN→MIA) | Cross-Route (MIA→BCN) |
|--------|-------------------|-------------------|----------------------|----------------------|
| R²(SOC) | 0.9992 | 0.9981 | 0.9839 | 0.9464 |
| MAE(SOC) | 0.43% | 0.81% | 2.31% | 4.38% |
| Temperature Range | 22°C to -25°C | 28°C to -28°C | Cross-domain | Cross-domain |

**5 Simultaneous Prediction Targets:**
- SOC (State of Charge) — Primary metric
- Battery Temperature
- State of Health (SOH)
- Remaining Capacity (kWh)
- Terminal Voltage (V)

## Model Architecture

```
RWKV-Battery (5.1M parameters)
├── Input Layer: 8 features → 256 hidden dim
├── RWKV Blocks × 6
│   ├── Time-Mixing (linear attention with exponential decay)
│   ├── Channel-Mixing (feed-forward with gating)
│   └── Layer Normalization
├── Output Head: 256 → 5 targets
└── Physics-Based Normalization (fixed physical ranges)
```

**Key Hyperparameters:**
- Hidden Dimension: 256
- Number of Layers: 6
- Sequence Length: 16
- Dropout: 0.1
- Learning Rate: 5e-4 with CosineAnnealingWarmRestarts
- Batch Size: 256

## Project Structure

```
GIT MODEL2/
├── README.md                              # This file
├── requirements.txt                        # Python dependencies
│
├── models/                                 # RWKV Architecture
│   └── rwkv_battery.py                     # Core RWKV model (Time-Mixing + Channel-Mixing)
│
├── training/                               # Training Pipeline
│   ├── train_barcelona.py                  # Route 1: Barcelona→Kirkenes training
│   ├── train_miami.py                      # Route 2: Miami→Winnipeg training
│   ├── train_cross_route.py                # Cross-route: BCN-trained → MIA validation
│   ├── train_reverse_cross_route.py        # Cross-route: MIA-trained → BCN validation
│   ├── train_battery_backbone.py           # Core training backbone
│   ├── run_ablation_study.py               # 7-config hyperparameter ablation
│   └── checkpoints/                        # Trained model weights
│       ├── best_battery_v5.pth             # Route 1 model (R²=0.9992)
│       ├── best_battery_miami.pth          # Route 2 model (R²=0.9981)
│       ├── best_battery_cross_route.pth    # BCN→MIA cross-route model
│       └── best_battery_reverse_cross_route.pth  # MIA→BCN cross-route model
│
├── data/                                   # Datasets
│   ├── epa_drive_cycles/                   # EPA UDDS reference data
│   │   └── udds.txt                        # Standard UDDS speed profile
│   ├── datasets/                           # Generated EPA-aligned datasets
│   │   ├── barcelona_arctic_EPA_aligned.json   # Route 1: 397,300 data points
│   │   └── miami_winnipeg_EPA_aligned.json     # Route 2: 407,962 data points
│   └── generators/                         # Data generation scripts
│       ├── generate_barcelona_data.py      # Route 1 physics simulator
│       ├── generate_miami_data.py          # Route 2 physics simulator (with noise)
│       └── generate_battery_data.py        # Core battery physics engine
│
├── validation/                             # Validation & Results
│   ├── validate_cross_route.py             # BCN→MIA cross-route validation
│   ├── validate_reverse_cross_route.py     # MIA→BCN cross-route validation
│   ├── validate_epa_compliance.py          # EPA UDDS compliance checker
│   └── results/                            # JSON result files
│       ├── consolidated_all_results.json   # All experimental results
│       ├── ablation_study.json             # 7-config ablation results
│       ├── cross_route_bcn_on_miami.json   # BCN→MIA per-segment R²
│       └── cross_route_miami_on_barcelona.json  # MIA→BCN per-segment R²
│
├── visualization/                          # Paper Figures
│   ├── generate_paper_figures.py           # Publication figure generator
│   ├── generate_analysis_figures.py        # Analysis visualization generator
│   └── figures/                            # Generated PNG figures
│       ├── B1_barcelona_warm_vs_cold.png   # Route 1 warm/cold comparison
│       ├── B2_miami_warm_vs_cold.png       # Route 2 warm/cold comparison
│       ├── B3_cross_route_comparison.png   # Cross-route overlay
│       ├── C1_temperature_systematic_analysis.png
│       ├── C2_rwkv_backbone_architecture.png
│       ├── C3_data_annotation_miami.png
│       ├── D1_ablation_study.png
│       ├── D2_final_comparison_table.png
│       └── v5_seg[1-6]_*.png              # Per-segment validation plots
│
├── dashboard/                              # Interactive Dashboard
│   ├── dashboard_app.py                    # Streamlit dashboard
│   ├── requirements.txt                    # Dashboard dependencies
│   └── run_dashboard.sh                    # Launch script
│
├── api/                                    # REST API Server
│   ├── battery_api.py                      # FastAPI backend (real-time prediction)
│   └── __init__.py
│
└── docs/                                   # Documentation
    └── paper_data_mapping.md               # Paper table → data file reference
```

## Routes & Datasets

### Route 1: Barcelona → Kirkenes (3,600 km)
European route spanning 6 climate zones from Mediterranean to Arctic.

| Segment | Route | Temperature | Climate Zone | R²(SOC) |
|---------|-------|-------------|-------------|---------|
| S1 | Barcelona → Lyon | 21°C | Mediterranean | 0.9991 |
| S2 | Lyon → Frankfurt | 18°C | Continental | 0.9997 |
| S3 | Frankfurt → Hamburg | 12°C | Marine West Coast | 0.9995 |
| S4 | Hamburg → Copenhagen | 8°C | Maritime | 0.9997 |
| S5 | Copenhagen → Oslo | 0°C | Subarctic | 0.9992 |
| S6 | Oslo → Kirkenes | -15°C | Arctic | 0.9981 |

### Route 2: Miami → Winnipeg (3,600 km)
North American route with 5 realistic noise sources injected.

| Segment | Route | Temperature | Climate Zone | R²(SOC) |
|---------|-------|-------------|-------------|---------|
| S1 | Miami → Atlanta | 24°C | Subtropical | 0.9980 |
| S2 | Atlanta → Nashville | 17°C | Appalachian | 0.9983 |
| S3 | Nashville → Chicago | 9°C | Great Plains | 0.9977 |
| S4 | Chicago → Minneapolis | -2°C | Midwest Winter | 0.9977 |
| S5 | Minneapolis → Fargo | -13°C | Northern Plains | 0.9984 |
| S6 | Fargo → Winnipeg | -23°C | Arctic Blast | 0.9986 |

## Cross-Route Validation (2×2 Matrix)

| Train \ Test | Barcelona | Miami |
|-------------|-----------|-------|
| **Barcelona** | R²=0.9992 (same-route) | R²=0.9839 (cross-route) |
| **Miami** | R²=0.9464 (cross-route) | R²=0.9981 (same-route) |

Cross-route validation uses **physics-based normalization** with fixed physical ranges to enable domain-invariant feature scaling.

## Physics-Based Data Generation

The simulation uses a two-factor thermal degradation model:

1. **Primary Factor (60-70%)**: Low temperature reduces usable battery capacity due to Li+ diffusion slowdown
2. **Secondary Factor (30-40%)**: Low temperature increases heating demand, raising energy consumption

All driving cycles are aligned to **EPA UDDS (Urban Dynamometer Driving Schedule)** standard speed profiles.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Training

```bash
# Train on Barcelona route
python training/train_barcelona.py

# Train on Miami route
python training/train_miami.py

# Cross-route validation
python training/train_cross_route.py
python training/train_reverse_cross_route.py

# Ablation study
python training/run_ablation_study.py
```

### 3. Launch Dashboard

```bash
cd dashboard
pip install -r requirements.txt
streamlit run dashboard_app.py
```

### 4. Start API Server

```bash
cd api
uvicorn battery_api:app --host 0.0.0.0 --port 8000
```

## Hardware Environment

- GPU: NVIDIA RTX 4090 (24GB VRAM)
- CPU: Intel Core i9-14900K
- RAM: 128GB DDR5
- CUDA: 12.x
- Framework: PyTorch 2.x

## Input Features (8)

| # | Feature | Physical Range | Unit |
|---|---------|---------------|------|
| 1 | Speed | 0 – 200 | km/h |
| 2 | Acceleration | -10 – 10 | m/s² |
| 3 | Ambient Temperature | -40 – 50 | °C |
| 4 | Current | -500 – 500 | A |
| 5 | SOC | 0 – 100 | % |
| 6 | Battery Temperature | -40 – 80 | °C |
| 7 | Voltage | 200 – 500 | V |
| 8 | Distance | 0 – 5000 | km |

## Ablation Study

| Configuration | R²(SOC) | MAE(SOC) | Params |
|--------------|---------|----------|--------|
| **Base (S16, H256, D0.1)** | 0.9982 | 0.718% | 5.1M |
| SEQ=8 | 0.9977 | 0.655% | 5.1M |
| SEQ=32 | 0.9983 | 0.732% | 5.1M |
| H=128 (small) | 0.9990 | 0.551% | 1.3M |
| H=512 (large) | 0.9989 | 0.558% | 20.5M |
| D=0.0 (no dropout) | 0.9989 | 0.551% | 5.1M |
| D=0.2 (more dropout) | 0.9973 | 0.851% | 5.1M |

## License

Copyright (c) 2026 NOK KO. All rights reserved.

## Citation

If you use this code or data in your research, please cite:

```bibtex
@article{nokko2026batteryrwkv,
  title={BatteryRWKV: RWKV-Based Multi-Task Prediction for EV Battery Management Under Extreme Weather Conditions},
  author={NOK KO},
  year={2026}
}
```
