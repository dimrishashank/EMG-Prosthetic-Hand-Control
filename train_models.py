"""
================================================================================
Project : Electromyography Based Prosthetic Limb Control using AI
Module  : Full Preprocessing, Feature Engineering, ML & 1D-CNN+Bi-LSTM Training
Dataset : dataset/master_10k_grasp_dataset.csv (10,000 real records, 4 subjects)
================================================================================
Trains and benchmarks:
  1. Classical ML Regressors (EMG -> Predicted Servo Output Voltage DC):
     - Linear Regression
     - Support Vector Regressor (SVR - RBF)
     - Random Forest Regressor (Literature Baseline Model)
  2. Classical ML Classifiers (EMG -> Grip Load / Zone):
     - SVM (RBF)
     - Random Forest Classifier (5-Load & 3-Zone Functional Grip)
  3. Deep Learning Extension (PyTorch Dual-Head 1D-CNN + Bi-LSTM):
     - Takes raw 200 ms (20-sample) EMG sequence tensors -> Jointly predicts
       Grip Zone Class + Continuous Servo Output Voltage (DC)
  4. Per-Subject Calibrated Random Forest Models (Subjects 1..4)

Outputs saved to:
  - models/  (trained .pkl, .pt, and metadata JSON)
  - results/ (high-resolution figures & metrics summary for End-Term PPT/Report)
================================================================================
"""

import os
import json
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
)

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

WIN_LEN = 20   # 200 ms @ 100 Hz
STRIDE = 5     # 50 ms stride (75% overlap)

LOAD_ORDER = ["Rest", "Bottle_250", "Bottle_500", "Bottle_750", "Bottle_1000"]
ZONE_ORDER = ["Rest", "Light_Med_Grip", "Power_Grip"]


class DualHeadCNNBiLSTM(nn.Module):
    """1D-CNN spatial feature extractor + Bi-LSTM temporal layers + Dual Prediction Heads."""

    def __init__(self, in_channels=2, num_classes=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),  # seq len 20 -> 10
            nn.Dropout(0.15),
        )
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=48,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.15,
        )
        self.shared = nn.Sequential(
            nn.Linear(48 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.cls_head = nn.Linear(64, num_classes)
        self.reg_head = nn.Linear(64, 1)

    def forward(self, x):
        # x: [B, T, C] -> Conv1d expects [B, C, T]
        c = self.conv(x.permute(0, 2, 1))
        c = c.permute(0, 2, 1)  # [B, T/2, 64]
        out, _ = self.lstm(c)
        feat = self.shared(out[:, -1, :])
        return self.cls_head(feat), self.reg_head(feat).squeeze(-1)


def extract_features(w_raw, w_tare, w_mvc):
    """Extract standard biomedical time-domain EMG features."""
    mav = float(np.mean(np.abs(w_tare)))
    rms = float(np.sqrt(np.mean(w_tare ** 2)))
    wl = float(np.sum(np.abs(np.diff(w_tare))))
    zc = float(np.sum((w_tare[:-1] * w_tare[1:] < 0) & (np.abs(np.diff(w_tare)) >= 0.01)))
    ssc = float(np.sum((np.diff(w_tare)[:-1] * np.diff(w_tare)[1:] < 0)))
    return [
        float(np.mean(w_raw)),
        float(np.mean(w_tare)),
        float(np.mean(w_mvc)),
        mav,
        rms,
        wl,
        zc,
        ssc,
        float(np.std(w_raw)),
        float(np.max(w_mvc)),
        float(np.min(w_mvc)),
    ]


FEATURE_NAMES = [
    "Mean_Raw_V", "Mean_Tare_V", "Mean_MVC", "MAV", "RMS",
    "WL", "ZC", "SSC", "Std_Raw_V", "Max_MVC", "Min_MVC"
]


def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path)
    # 1. Listwise NaN deletion
    before_n = len(df)
    df = df.dropna(subset=["Subject_ID", "Condition", "Load_ml", "EMG sensor reading", "Force sensor reading", "Output voltage (DC)"]).copy()
    print(f"[+] Loaded {before_n:,} records -> after NaN deletion: {len(df):,} records")

    # 2. Compute per-subject resting tare and MVC scale (3s startup calibration law)
    rest_map = df[df["Condition"] == "Rest"].groupby("Subject_ID")["Voltage_EMG (DC)"].mean().to_dict()
    mvc_map = df.groupby("Subject_ID")["Voltage_EMG (DC)"].quantile(0.95).to_dict()

    df["V_tare"] = df.apply(lambda r: r["Voltage_EMG (DC)"] - rest_map[r["Subject_ID"]], axis=1)
    df["MVC_norm"] = df.apply(
        lambda r: (r["Voltage_EMG (DC)"] - rest_map[r["Subject_ID"]]) / max(1e-4, mvc_map[r["Subject_ID"]] - rest_map[r["Subject_ID"]]),
        axis=1,
    )

    # 3. Sliding window segmentation (200 ms window, 50 ms stride)
    feat_rows, seq_list, y_volt_list, cond_list, zone_list, sid_list = [], [], [], [], [], []
    # Also construct strict chronological split indices (first 80% time vs last 20% time per block)
    is_time_test = []

    for (sid, cond, load_ml), grp in df.groupby(["Subject_ID", "Condition", "Load_ml"], sort=False):
        v_raw = grp["Voltage_EMG (DC)"].to_numpy(dtype=float)
        v_tare = grp["V_tare"].to_numpy(dtype=float)
        v_mvc = grp["MVC_norm"].to_numpy(dtype=float)
        v_out = grp["Output voltage (DC)"].to_numpy(dtype=float)
        zone = "Rest" if load_ml == 0 else ("Light_Med_Grip" if load_ml <= 750 else "Power_Grip")

        split_cut = int(len(grp) * 0.8)
        for i in range(0, len(grp) - WIN_LEN + 1, STRIDE):
            # Keep leakage-free time boundary clean (skip windows straddling 80% split)
            if i < split_cut and (i + WIN_LEN) > split_cut:
                continue
            feat_rows.append(extract_features(v_raw[i:i + WIN_LEN], v_tare[i:i + WIN_LEN], v_mvc[i:i + WIN_LEN]))
            seq_list.append(np.stack([v_tare[i:i + WIN_LEN], v_mvc[i:i + WIN_LEN]], axis=-1))
            y_volt_list.append(float(np.mean(v_out[i:i + WIN_LEN])))
            cond_list.append(cond)
            zone_list.append(zone)
            sid_list.append(int(sid))
            is_time_test.append((i + WIN_LEN) > split_cut)

    X_feat = np.array(feat_rows, dtype=np.float32)
    X_seq = np.array(seq_list, dtype=np.float32)
    y_volt = np.array(y_volt_list, dtype=np.float32)
    y_cond = np.array(cond_list, dtype=object)
    y_zone = np.array(zone_list, dtype=object)
    sids = np.array(sid_list, dtype=np.int32)
    time_mask = np.array(is_time_test, dtype=bool)

    return df, rest_map, mvc_map, X_feat, X_seq, y_volt, y_cond, y_zone, sids, time_mask


def train_cnn_bilstm(X_seq_tr, yz_tr, yv_tr, X_seq_te, yz_te, yv_te, epochs=55):
    device = torch.device("cpu")
    model = DualHeadCNNBiLSTM(in_channels=2, num_classes=len(ZONE_ORDER)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce_loss_fn = nn.CrossEntropyLoss()
    mse_loss_fn = nn.MSELoss()

    tr_ds = TensorDataset(torch.from_numpy(X_seq_tr), torch.from_numpy(yz_tr).long(), torch.from_numpy(yv_tr))
    tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)

    history = {"train_loss": [], "val_loss": [], "val_r2": [], "val_acc": []}
    X_te_t = torch.from_numpy(X_seq_te).to(device)

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by_c, by_v in tr_loader:
            optimizer.zero_grad()
            logits, v_pred = model(bx)
            loss = 0.4 * ce_loss_fn(logits, by_c) + 0.6 * mse_loss_fn(v_pred, by_v)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(bx)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            logits_te, v_pred_te = model(X_te_t)
            val_loss = float(0.4 * ce_loss_fn(logits_te, torch.from_numpy(yz_te).long()) +
                             0.6 * mse_loss_fn(v_pred_te, torch.from_numpy(yv_te)))
            v_np = v_pred_te.numpy()
            c_np = logits_te.argmax(dim=1).numpy()
            val_r2 = r2_score(yv_te, v_np)
            val_acc = accuracy_score(yz_te, c_np)

        history["train_loss"].append(running_loss / len(X_seq_tr))
        history["val_loss"].append(val_loss)
        history["val_r2"].append(val_r2 * 100.0)
        history["val_acc"].append(val_acc * 100.0)

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits_final, v_final = model(X_te_t[:1])
    inf_ms = (time.perf_counter() - t0) * 1000.0

    with torch.no_grad():
        logits_all, v_all = model(X_te_t)
    return model, history, v_all.numpy(), logits_all.argmax(dim=1).numpy(), inf_ms


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    df, rest_map, mvc_map, X_feat, X_seq, y_volt, y_cond, y_zone, sids, time_mask = load_and_prepare(
        "dataset/master_10k_grasp_dataset.csv"
    )

    cond_to_id = {c: i for i, c in enumerate(LOAD_ORDER)}
    zone_to_id = {z: i for i, z in enumerate(ZONE_ORDER)}
    yc_ids = np.array([cond_to_id[c] for c in y_cond], dtype=np.int64)
    yz_ids = np.array([zone_to_id[z] for z in y_zone], dtype=np.int64)

    # 80/20 Stratified Split
    idx_all = np.arange(len(X_feat))
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.20, random_state=SEED, stratify=yc_ids)

    X_tr, X_te = X_feat[tr_idx], X_feat[te_idx]
    yr_tr, yr_te = y_volt[tr_idx], y_volt[te_idx]
    yc_tr, yc_te = yc_ids[tr_idx], yc_ids[te_idx]
    yz_tr, yz_te = yz_ids[tr_idx], yz_ids[te_idx]

    # ------------------------------------------------------------------
    # 1. REGRESSION BENCHMARK (EMG -> Servo Output Voltage DC)
    # ------------------------------------------------------------------
    reg_models = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=10.0, gamma="scale")),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=SEED),
    }

    reg_results = {}
    reg_preds = {}
    print("\n=== REGRESSION RESULTS (80/20 Split on 10,000-Record Corpus) ===")
    for name, model in reg_models.items():
        model.fit(X_tr, yr_tr)
        t0 = time.perf_counter()
        pred = model.predict(X_te)
        ms_per_sample = ((time.perf_counter() - t0) / len(X_te)) * 1000.0
        r2 = r2_score(yr_te, pred) * 100.0
        mse = mean_squared_error(yr_te, pred)
        mae = mean_absolute_error(yr_te, pred)
        cv_r2 = cross_val_score(model, X_feat, y_volt, cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2").mean() * 100.0
        reg_results[name] = {
            "R2_pct": round(float(r2), 2),
            "CV5_R2_pct": round(float(cv_r2), 2),
            "MSE": round(float(mse), 5),
            "MAE_V": round(float(mae), 4),
            "Infer_ms": round(float(ms_per_sample), 4),
        }
        reg_preds[name] = pred
        print(f"  {name:20s} | R2 = {r2:6.2f}% (5-Fold CV: {cv_r2:6.2f}%) | MSE = {mse:.5f} | MAE = {mae:.4f}V")

    # Save primary Random Forest Regressor
    rf_reg = reg_models["Random Forest"]
    with open("models/rf_force_regressor.pkl", "wb") as f:
        pickle.dump(rf_reg, f)

    # Ensure 1-D %MVC regressor exists for Mode 1 LUT in live_prosthetic_demo.py
    rf_mvc_path = "models/rf_mvc_live.pkl"
    if not os.path.exists(rf_mvc_path):
        X_mvc_1d = df["MVC_norm"].clip(0.0, 1.0).to_numpy(dtype=np.float32).reshape(-1, 1)
        y_mvc_1d = df["Output voltage (DC)"].to_numpy(dtype=np.float32)
        rf_mvc_live = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=SEED).fit(X_mvc_1d, y_mvc_1d)
        with open(rf_mvc_path, "wb") as f:
            pickle.dump(rf_mvc_live, f)

    # ------------------------------------------------------------------
    # 2. CLASSIFICATION BENCHMARK (EMG -> 5 Loads & 3 Grip Zones)
    # ------------------------------------------------------------------
    rf_cls5 = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(X_tr, yc_tr)
    svm_cls5 = make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale")).fit(X_tr, yc_tr)
    rf_cls3 = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(X_tr, yz_tr)

    pred_c5_rf = rf_cls5.predict(X_te)
    pred_c5_svm = svm_cls5.predict(X_te)
    pred_c3_rf = rf_cls3.predict(X_te)

    with open("models/rf_grip_classifier.pkl", "wb") as f:
        pickle.dump({"model_5load": rf_cls5, "model_3zone": rf_cls3, "load_order": LOAD_ORDER, "zone_order": ZONE_ORDER}, f)

    print("\n=== CLASSIFICATION RESULTS ===")
    print(f"  SVM (RBF) 5-Load Acc         : {accuracy_score(yc_te, pred_c5_svm)*100:.2f}% | F1: {f1_score(yc_te, pred_c5_svm, average='macro')*100:.2f}%")
    print(f"  Random Forest 5-Load Acc     : {accuracy_score(yc_te, pred_c5_rf)*100:.2f}% | F1: {f1_score(yc_te, pred_c5_rf, average='macro')*100:.2f}%")
    print(f"  Random Forest 3-Zone Grip Acc: {accuracy_score(yz_te, pred_c3_rf)*100:.2f}% | F1: {f1_score(yz_te, pred_c3_rf, average='macro')*100:.2f}%")

    # ------------------------------------------------------------------
    # 3. DEEP LEARNING: Dual-Head 1D-CNN + Bi-LSTM
    # ------------------------------------------------------------------
    print("\n=== TRAINING DUAL-HEAD 1D-CNN + Bi-LSTM ===")
    dl_model, dl_hist, dl_v_pred, dl_c_pred, dl_inf_ms = train_cnn_bilstm(
        X_seq[tr_idx], yz_tr, yr_tr, X_seq[te_idx], yz_te, yr_te, epochs=55
    )
    dl_r2 = r2_score(yr_te, dl_v_pred) * 100.0
    dl_mse = mean_squared_error(yr_te, dl_v_pred)
    dl_mae = mean_absolute_error(yr_te, dl_v_pred)
    dl_acc = accuracy_score(yz_te, dl_c_pred) * 100.0
    dl_f1 = f1_score(yz_te, dl_c_pred, average="macro") * 100.0

    reg_results["1D-CNN + Bi-LSTM"] = {
        "R2_pct": round(float(dl_r2), 2),
        "CV5_R2_pct": None,
        "MSE": round(float(dl_mse), 5),
        "MAE_V": round(float(dl_mae), 4),
        "Infer_ms": round(float(dl_inf_ms), 4),
    }
    reg_preds["1D-CNN + Bi-LSTM"] = dl_v_pred
    torch.save(dl_model.state_dict(), "models/cnn_bilstm_model.pt")
    print(f"  1D-CNN + Bi-LSTM (Dual-Head) | Force R2 = {dl_r2:.2f}% | MSE = {dl_mse:.5f} | 3-Zone Grip Acc = {dl_acc:.2f}% | Infer = {dl_inf_ms:.2f} ms")

    # ------------------------------------------------------------------
    # 4. PER-SUBJECT PERSONALIZED MODELS (Individual Calibration Benchmark)
    # ------------------------------------------------------------------
    per_subject_stats = {}
    print("\n=== PER-SUBJECT CALIBRATED RANDOM FOREST BENCHMARK ===")
    for sid in sorted(np.unique(sids)):
        mask = sids == sid
        Xs, yvs, ycs = X_feat[mask], y_volt[mask], yc_ids[mask]
        Xs_tr, Xs_te, yv_s_tr, yv_s_te, yc_s_tr, yc_s_te = train_test_split(
            Xs, yvs, ycs, test_size=0.20, random_state=SEED, stratify=ycs
        )
        m_reg = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xs_tr, yv_s_tr)
        m_cls = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xs_tr, yc_s_tr)
        pv = m_reg.predict(Xs_te)
        pc = m_cls.predict(Xs_te)
        r2_s = r2_score(yv_s_te, pv) * 100.0
        mse_s = mean_squared_error(yv_s_te, pv)
        acc_s = accuracy_score(yc_s_te, pc) * 100.0
        per_subject_stats[f"Subject_{sid}"] = {
            "R2_pct": round(float(r2_s), 2),
            "MSE": round(float(mse_s), 4),
            "Acc_5Load_pct": round(float(acc_s), 2),
        }
        with open(f"models/subject_{sid}_rf.pkl", "wb") as f:
            pickle.dump({"regressor": m_reg, "classifier": m_cls, "v_rest": rest_map[sid], "v_mvc": mvc_map[sid]}, f)
        print(f"  Subject {sid} | RF R2 = {r2_s:6.2f}% | MSE = {mse_s:.4f} | 5-Load Acc = {acc_s:6.2f}%")

    # Save calibration & full metrics metadata
    summary = {
        "dataset_rows": int(len(df)),
        "window_samples": int(len(X_feat)),
        "subjects": [int(s) for s in sorted(np.unique(sids))],
        "rest_calibration_V": {int(k): round(float(v), 4) for k, v in rest_map.items()},
        "mvc_calibration_V": {int(k): round(float(v), 4) for k, v in mvc_map.items()},
        "regression_pooled": reg_results,
        "classification_pooled": {
            "SVM_5Load_Acc_pct": round(float(accuracy_score(yc_te, pred_c5_svm) * 100.0), 2),
            "RF_5Load_Acc_pct": round(float(accuracy_score(yc_te, pred_c5_rf) * 100.0), 2),
            "RF_3Zone_Acc_pct": round(float(accuracy_score(yz_te, pred_c3_rf) * 100.0), 2),
            "CNN_BiLSTM_3Zone_Acc_pct": round(float(dl_acc), 2),
            "CNN_BiLSTM_3Zone_F1_pct": round(float(dl_f1), 2),
        },
        "per_subject_rf": per_subject_stats,
    }
    with open("results/metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ------------------------------------------------------------------
    # 5. GENERATE PRESENTATION & REPORT CHARTS
    # ------------------------------------------------------------------
    plt.rcParams.update({"font.size": 10})

    # Chart 1: Model R2 & MSE Comparison
    names = ["Linear Regression", "SVR (RBF)", "Random Forest", "1D-CNN + Bi-LSTM"]
    r2_vals = [reg_results[n]["R2_pct"] for n in names]
    mse_vals = [reg_results[n]["MSE"] for n in names]
    colors = ["#64748b", "#f59e0b", "#16a34a", "#2563eb"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    bars1 = ax1.bar(names, r2_vals, color=colors, width=0.55)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("R² Score (%)")
    ax1.set_title("Force/Voltage Prediction Accuracy (R² Score - Higher is Better)")
    ax1.grid(axis="y", ls="--", alpha=0.4)
    ax1.tick_params(axis="x", rotation=12)
    for b, v in zip(bars1, r2_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontweight="bold")

    bars2 = ax2.bar(names, mse_vals, color=colors, width=0.55)
    ax2.set_ylim(0, max(mse_vals) * 1.22)
    ax2.set_ylabel("Mean Squared Error (MSE in V²)")
    ax2.set_title("Prediction Error (MSE - Lower is Better)")
    ax2.grid(axis="y", ls="--", alpha=0.4)
    ax2.tick_params(axis="x", rotation=12)
    for b, v in zip(bars2, mse_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(mse_vals) * 0.025, f"{v:.4f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig("results/model_comparison_r2_mse.png", dpi=180)
    plt.close()

    # Chart 2: Actual vs Predicted Voltage (Best Pooled Model)
    best_name = max(names, key=lambda n: reg_results[n]["R2_pct"])
    best_pred = reg_preds[best_name]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    ax1.scatter(yr_te, best_pred, alpha=0.45, s=18, color="#2563eb", edgecolors="none")
    lims = [0, max(yr_te.max(), best_pred.max()) * 1.05]
    ax1.plot(lims, lims, "r--", lw=1.8, label="Ideal Prediction (y = x)")
    ax1.set_xlabel("Actual Fingertip FSR Output Voltage (V)")
    ax1.set_ylabel("AI Predicted Servo Voltage (V)")
    ax1.set_title(f"{best_name}: Actual vs. Predicted Voltage (R² = {reg_results[best_name]['R2_pct']:.1f}%)")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend()

    order_idx = np.argsort(yr_te)
    ax2.plot(yr_te[order_idx], label="Actual Target Voltage (FSR)", color="#0f172a", lw=1.8)
    ax2.plot(best_pred[order_idx], label=f"{best_name} Prediction (EMG only)", color="#16a34a", lw=1.1, alpha=0.8)
    ax2.set_xlabel("Test Samples (Sorted by Load Level)")
    ax2.set_ylabel("Output Voltage (V DC)")
    ax2.set_title("Sorted Test Curve: Target vs. EMG-Predicted Drive Voltage")
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend()
    plt.tight_layout()
    plt.savefig("results/actual_vs_predicted_voltage.png", dpi=180)
    plt.close()

    # Chart 3: Confusion Matrix (5-Load & 3-Zone)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=180)
    cm5 = confusion_matrix(yc_te, pred_c5_rf)
    ConfusionMatrixDisplay(cm5, display_labels=["Rest", "250ml", "500ml", "750ml", "1000ml"]).plot(ax=ax1, cmap="Blues", colorbar=False)
    ax1.set_title(f"5-Load Classification (RF Acc = {accuracy_score(yc_te, pred_c5_rf)*100:.1f}%)")

    cm3 = confusion_matrix(yz_te, dl_c_pred)
    ConfusionMatrixDisplay(cm3, display_labels=["Rest", "Light/Med", "Power Grip"]).plot(ax=ax2, cmap="Greens", colorbar=False)
    ax2.set_title(f"3-Zone Grip (1D-CNN+BiLSTM Acc = {dl_acc:.1f}%)")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix_grip.png", dpi=180)
    plt.close()

    # Chart 4: Per-Subject Calibration Performance + Feature Importance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    s_labels = [f"Subject {s}" for s in sorted(np.unique(sids))]
    s_r2 = [per_subject_stats[f"Subject_{s}"]["R2_pct"] for s in sorted(np.unique(sids))]
    s_acc = [per_subject_stats[f"Subject_{s}"]["Acc_5Load_pct"] for s in sorted(np.unique(sids))]
    x_pos = np.arange(len(s_labels))
    w = 0.35
    b1 = ax1.bar(x_pos - w/2, s_r2, width=w, label="Force R² (%)", color="#2563eb")
    b2 = ax1.bar(x_pos + w/2, s_acc, width=w, label="5-Load Acc (%)", color="#16a34a")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(s_labels)
    ax1.set_ylim(0, 108)
    ax1.set_title("Per-Subject Calibrated Random Forest Performance")
    ax1.grid(axis="y", ls="--", alpha=0.4)
    ax1.legend(loc="lower right")
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    imps = rf_reg.feature_importances_
    imp_idx = np.argsort(imps)
    ax2.barh([FEATURE_NAMES[i] for i in imp_idx], imps[imp_idx], color="#0891b2")
    ax2.set_xlabel("Random Forest Feature Importance")
    ax2.set_title("Most Influential Time-Domain EMG Features")
    ax2.grid(axis="x", ls="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("results/per_subject_and_features.png", dpi=180)
    plt.close()

    # Chart 5: CNN+BiLSTM Training Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), dpi=180)
    ep_x = range(1, len(dl_hist["train_loss"]) + 1)
    ax1.plot(ep_x, dl_hist["train_loss"], label="Train Multi-Task Loss", lw=2)
    ax1.plot(ep_x, dl_hist["val_loss"], label="Validation Loss", lw=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Joint Loss (0.4*CE + 0.6*MSE)")
    ax1.set_title("1D-CNN + Bi-LSTM Training Convergence")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend()

    ax2.plot(ep_x, dl_hist["val_r2"], label="Validation Force R² (%)", color="#2563eb", lw=2)
    ax2.plot(ep_x, dl_hist["val_acc"], label="Validation 3-Zone Acc (%)", color="#16a34a", lw=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 102)
    ax2.set_title("1D-CNN + Bi-LSTM Validation Metrics")
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend()
    plt.tight_layout()
    plt.savefig("results/cnn_bilstm_training_curve.png", dpi=180)
    plt.close()

    print("\n[+] Saved all trained models in models/ and 5 charts in results/!")


if __name__ == "__main__":
    main()
