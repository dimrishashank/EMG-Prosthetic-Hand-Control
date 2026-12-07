# Electromyography-Based Prosthetic Limb Control Using AI

**A dual-sensor supervised, sensorless-deployed cyber-physical AI pipeline for real-time proportional grip control on a sub-INR 5,000 5-finger prosthetic hand.**

<p align="center">
  <img src="paper_figures/fig1_prototype_hero.png" alt="Physical 5-Finger Prosthetic Hand Prototype under Forearm sEMG Control" width="95%"/>
</p>

---

## Overview

Low-cost myoelectric prostheses typically rely on binary surface electromyography (sEMG) thresholding, leaving users unable to grade grip force between fragile and heavy objects. Conversely, mounting permanent Force-Sensitive Resistors (FSRs) onto articulated prosthetic fingertips adds fragile hinge wiring, mechanical wear, and higher cost.

This project decouples **training-time tactile supervision** from **deployment-time sensorless control**:

1. **Phase I — Offline Dual-Sensor Supervision:** Synchronized forearm sEMG (`MyoWare AT-04-001` on `A0`) and a fingertip FSR with a `1 kΩ` pull-down divider (`A1`) are digitized at `100 Hz` (`10-bit` ADC, `115,200` baud) across `4` subjects and `5` bottle loads (`0 ml` Rest to `1,000 ml`), producing **`10,000` zero-NaN samples** (`1,880` sliding windows of `200 ms`, `50 ms` stride).
2. **Phase II — Online Sensorless Proportional Control:** The FSR harness is completely removed. A fast `2.5 s` rest + `2.5 s` firm-flex `%MVC` calibration normalizes each user's muscle activation to drive either a **`1,001`-point Hybrid Random Forest Lookup Table** (`<0.001 ms` lookup, `72.0 ms` total loop latency) or a **`112,932`-parameter Dual-Head `1D-CNN + Bi-LSTM`** (`0.95 ms` warm CPU inference, `73.0 ms` total loop latency) commanding a `2`-servo underactuated hand via brownout-safe alternating PWM ticks.

<p align="center">
  <img src="paper_figures/fig2_system_architecture.png" alt="Two-Phase Cyber-Physical System Architecture" width="95%"/>
</p>

---

## Key Engineering Highlights

- **Leakage-Free Dual-Protocol Benchmarking:** Evaluated across **Pooled Stratified 80/20** (`1,504` train / `376` test windows), **Leakage-Free Chronological 80/20** (`1,540` train / `340` test windows holding out unseen late-hold temporal blocks with zero window overlap), and **4-Fold Leave-One-Subject-Out (LOSO)** cross-subject generalization.
- **Sub-100 ms Real-Time Execution:** Meets the `<100 ms` clinical myocontrol latency constraint via `72.0 ms` (Mode 1 LUT) and `73.0 ms` (Mode 2 PyTorch CPU inference), compared against `110.4 ms` for unoptimized `200`-tree Random Forest traversal.
- **Anti-Brownout Embedded Firmware:** Prevents USB `5 V` rail resets when driving two `SG90` micro-servos simultaneously by staggering boot attachment (`250 ms` / `150 ms`), alternating servo ticks every `12 ms`, clamping slew to `2.5°/tick`, and suppressing redundant `Servo.write()` calls (`prosthetic_hand_control.ino`).
- **Hardware Signal Integrity:** Replaced Arduino `INPUT_PULLUP` FSR saturation (`~989` counts) with an external `1 kΩ` pull-down voltage divider (`0–3.157 V` clean dynamic range) and applied a `150 ms` causal median filter to reject servo switching transients.

---

## Benchmark Results

All metrics below are generated directly from `dataset/master_10k_grasp_dataset.csv` via `run_paper_benchmarks_and_figures.py` and logged in `paper_benchmarks_summary.json`.

### Regression & Classification (Pooled vs. Leakage-Free Chronological 80/20)

| Evaluation Protocol | Model | Force $R^2$ (%) | MSE ($\mathrm{V}^2$) | MAE (V) | 5-Load Acc (%) | 3-Zone Acc / Macro-F1 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Pooled 80/20** | Linear Regression | 64.72 | 0.38473 | 0.5131 | — | — |
| **Pooled 80/20** | SVR (RBF) | 83.54 | 0.17945 | 0.2891 | 85.37 | — |
| **Pooled 80/20** | **Random Forest (200 trees)** | **86.00** | **0.15271** | **0.2044** | **86.70** | **93.62 / 92.98** |
| **Pooled 80/20** | Dual-Head `1D-CNN + Bi-LSTM` | 83.32 | 0.18193 | 0.2588 | — | 92.02 / 91.31 |
| **Chrono 80/20** | Linear Regression | 48.86 | 0.54472 | 0.6114 | — | — |
| **Chrono 80/20** | SVR (RBF) | 68.92 | 0.33108 | 0.3981 | 74.71 | — |
| **Chrono 80/20** | Random Forest (200 trees) | 59.07 | 0.43602 | 0.4051 | 73.82 | 88.82 / 87.12 |
| **Chrono 80/20** | **Dual-Head `1D-CNN + Bi-LSTM`** | **77.16** | **0.24332** | **0.3302** | — | **94.71 / 94.00** |

### Cross-Subject (4-Fold LOSO) & End-to-End Latency

- **4-Fold LOSO Generalization (`Rest`/`%MVC`-Calibrated RF):** **`82.61% ± 7.05%`** mean 3-zone grip accuracy (up to `93.83%` on Subject 3), outperforming uncalibrated 8-feature RF (`81.17% ± 7.23%`) and raw DL (`76.17% ± 14.47%`).
- **End-to-End Pipeline Latency (`10 ms` UART + `50 ms` hop + AI + `12 ms` servo tick):**
  - **Mode 1 (`Hybrid RF LUT`, `<0.001 ms`):** **`72.0 ms`**
  - **Mode 2 (`Dual-Head 1D-CNN + Bi-LSTM`, `0.950 ms` CPU):** **`73.0 ms`**
  - **Mode 3 (`Full 200-Tree RF`, `38.41 ms` feature + tree traversal):** `110.4 ms` (exceeds `100 ms` threshold)

<p align="center">
  <img src="paper_figures/fig5_model_comparison.png" alt="Pooled vs Chronological Regression Comparison" width="48%"/>
  <img src="paper_figures/fig10_latency_breakdown.png" alt="Real-Time Control Latency Budget" width="48%"/>
</p>

<p align="center">
  <img src="paper_figures/fig9_video_sequence.png" alt="Live Hardware Actuation Sequence" width="95%"/>
</p>

---

## Hardware Platform & Pinout

- **Microcontroller:** Arduino Uno R3 (`ATmega328P`, `115,200` baud USB UART)
- **Myoelectric Sensor:** MyoWare `AT-04-001` analog envelope (`A0`) with `3x` Ag/AgCl snap electrodes (`MID`, `END`, `REF`)
- **Offline Tactile Supervision:** `38.1 mm` Force-Sensitive Resistor (`A1`) with external `1 kΩ` pull-down resistor
- **Actuation:** 3D-printed 5-finger PLA tendon hand driven by `2x SG90` micro-servos:
  - **Pin 9 (`Servo 1` — Ring / Pinky):** Open `30°` → Closed `140°`
  - **Pin 10 (`Servo 2` — Thumb / Index / Middle):** Open `159°` → Closed `30°`
- **Prototype BOM Cost:** `INR 4,850`

---

## Repository Structure

```text
├── firmware/
│   ├── emg_fsr_acquisition/emg_fsr_acquisition.ino   # Phase I: 100 Hz dual-channel sEMG + FSR logger
│   └── prosthetic_hand_control/prosthetic_hand_control.ino  # Phase II: Anti-brownout alternating PWM controller
├── dataset/
│   ├── master_10k_grasp_dataset.csv                  # Curated 10,000-row 4-subject x 5-load corpus (0 NaNs)
│   ├── subject_{1..4}_grasp.csv                      # Per-subject 2,500-row acquisitions + summary plots
│   └── Table1_Full_Dataset.csv                       # 4-column benchmark format
├── models/
│   ├── cnn_bilstm_model.pt                           # Trained 112,932-param PyTorch DualHeadCNNBiLSTM weights
│   ├── rf_mvc_live.pkl                               # 1-D %MVC Random Forest used to build the 1,001-pt LUT
│   ├── rf_force_regressor.pkl                        # 200-tree 11-feature RF regressor
│   ├── rf_grip_classifier.pkl                        # 5-load & 3-zone RF classifiers
│   ├── subject_{1..4}_rf.pkl                         # Per-subject calibrated RF models
│   └── hand_calibration.json                         # Verified safe servo angle limits
├── results/                                          # Training curves, metrics_summary.json, and diagnostic plots
├── paper_figures/                                    # 11 publication-grade vector PDF & 600-DPI PNG figures
├── images and videos/                                # Hardware setup photos & 29.67s live demonstration video
├── collect_emg_data.py                               # Multi-gesture EMG+FSR acquisition utility
├── collect_bottle_grasp_dataset.py                   # Continuous object-grasp logger
├── collect_full_dataset.py                           # Guided 4-subject x 5-load 10k dataset collector
├── format_to_paper_dataset.py                        # Table 1 schema exporter
├── train_models.py                                   # Feature extraction, ML/DL training & evaluation
├── run_paper_benchmarks_and_figures.py               # Full Pooled/Chrono/LOSO/Ablation benchmark & figure suite
├── live_prosthetic_demo.py                           # 3-mode real-time controller & servo calibration CLI
├── paper_benchmarks_summary.json                     # Complete benchmark metrics artifact
└── requirements.txt                                  # Python dependencies
```

---

## Quick Start

### 1. Install Python Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (or: source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

### 2. Reproduce Model Training & Benchmarks (No Hardware Required)
```bash
# Train classical ML + PyTorch Dual-Head 1D-CNN+Bi-LSTM models and export results/
python train_models.py

# Run full Pooled, Leakage-Free Chronological, LOSO, and Ablation benchmarks + regenerate figures
python run_paper_benchmarks_and_figures.py
```

### 3. Hardware Acquisition & Live Control (Requires Arduino Uno R3)
1. **Phase I (Optional Data Collection):** Flash `firmware/emg_fsr_acquisition/emg_fsr_acquisition.ino` and run:
   ```bash
   python collect_full_dataset.py
   ```
2. **Phase II (Live Sensorless Control):** Flash `firmware/prosthetic_hand_control/prosthetic_hand_control.ino` and run:
   ```bash
   python live_prosthetic_demo.py
   ```
   - Option `[1]` calibrates safe open/close servo angles (`models/hand_calibration.json`).
   - Option `[2]` runs a `2.5 s` Rest + `2.5 s` Flex calibration and starts live control in **Mode 1 (Hybrid RF LUT)**, **Mode 2 (1D-CNN + Bi-LSTM)**, or **Mode 3 (200-Tree RF Baseline)**.

---

## Author

**Shashank Dimri** — [GitHub](https://github.com/dimrishashank) | [LinkedIn](https://www.linkedin.com/in/shashank-dimri)
