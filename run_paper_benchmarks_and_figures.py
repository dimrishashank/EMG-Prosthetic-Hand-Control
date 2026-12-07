"""
================================================================================
Project : Electromyography Based Prosthetic Limb Control using AI
Module  : Publication Benchmarks (Pooled, Chronological, LOSO, Ablation)
          & Vector/600-DPI IEEE Figure Generation Suite
================================================================================
Generates:
  - paper_benchmarks_summary.json
  - paper_figures/fig1_prototype_hero.{pdf,png}
  - paper_figures/fig2_system_architecture.{pdf,png}
  - paper_figures/fig3_signal_conditioning_psd.{pdf,png}
  - paper_figures/fig4_cnn_bilstm_topology.{pdf,png}
  - paper_figures/fig5_model_comparison.{pdf,png}
  - paper_figures/fig6_actual_vs_predicted.{pdf,png}
  - paper_figures/fig7_confusion_matrices.{pdf,png}
  - paper_figures/fig8_subject_loso_and_features.{pdf,png}
  - paper_figures/fig9_video_sequence.{pdf,png}
  - paper_figures/fig10_latency_breakdown.{pdf,png}
  - paper_figures/fig11_live_control_simulation.{pdf,png}
================================================================================
"""

import os
import json
import time
import pickle
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from scipy import signal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
)

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from train_models import DualHeadCNNBiLSTM, extract_features, FEATURE_NAMES, LOAD_ORDER, ZONE_ORDER

SEED = 42
FS = 100.0
OUT_DIR = "paper_figures"

# IEEE Publication Matplotlib Settings + Okabe-Ito Palette
OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "slate": "#475569",
    "dark": "#0F172A",
    "light": "#F8FAFC",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def save_ieee_fig(fig, stem):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.pdf"), format="pdf")
    fig.savefig(os.path.join(OUT_DIR, f"{stem}.png"), format="png", dpi=600)
    plt.close(fig)


def build_windows(df, win_len=20, stride=5, fit_stats_on_train_only=True):
    """Build sliding windows with explicit leakage-free chronological time_mask."""
    df = df.copy()
    if fit_stats_on_train_only:
        # Use strictly the first 80% of each condition block to compute subject Rest & MVC calibration
        train_parts = []
        for (sid, cond, load_ml), grp in df.groupby(["Subject_ID", "Condition", "Load_ml"], sort=False):
            cut = int(len(grp) * 0.8)
            train_parts.append(grp.iloc[:cut])
        df_cal = pd.concat(train_parts, ignore_index=True)
        rest_map = df_cal[df_cal["Condition"] == "Rest"].groupby("Subject_ID")["Voltage_EMG (DC)"].mean().to_dict()
        mvc_map = df_cal.groupby("Subject_ID")["Voltage_EMG (DC)"].quantile(0.95).to_dict()
    else:
        rest_map = df[df["Condition"] == "Rest"].groupby("Subject_ID")["Voltage_EMG (DC)"].mean().to_dict()
        mvc_map = df.groupby("Subject_ID")["Voltage_EMG (DC)"].quantile(0.95).to_dict()

    df["V_tare"] = df.apply(lambda r: r["Voltage_EMG (DC)"] - rest_map[r["Subject_ID"]], axis=1)
    df["MVC_norm"] = df.apply(
        lambda r: (r["Voltage_EMG (DC)"] - rest_map[r["Subject_ID"]]) / max(1e-4, mvc_map[r["Subject_ID"]] - rest_map[r["Subject_ID"]]),
        axis=1,
    )

    feat_rows, seq_list, y_volt_list, cond_list, zone_list, sid_list, is_test = [], [], [], [], [], [], []
    for (sid, cond, load_ml), grp in df.groupby(["Subject_ID", "Condition", "Load_ml"], sort=False):
        v_raw = grp["Voltage_EMG (DC)"].to_numpy(dtype=float)
        v_tare = grp["V_tare"].to_numpy(dtype=float)
        v_mvc = grp["MVC_norm"].to_numpy(dtype=float)
        v_out = grp["Output voltage (DC)"].to_numpy(dtype=float)
        zone = "Rest" if load_ml == 0 else ("Light_Med_Grip" if load_ml <= 750 else "Power_Grip")

        split_cut = int(len(grp) * 0.8)
        for i in range(0, len(grp) - win_len + 1, stride):
            if i < split_cut and (i + win_len) > split_cut:
                continue
            feat_rows.append(extract_features(v_raw[i:i + win_len], v_tare[i:i + win_len], v_mvc[i:i + win_len]))
            seq_list.append(np.stack([v_tare[i:i + win_len], v_mvc[i:i + win_len]], axis=-1))
            y_volt_list.append(float(np.mean(v_out[i:i + win_len])))
            cond_list.append(cond)
            zone_list.append(zone)
            sid_list.append(int(sid))
            is_test.append((i + win_len) > split_cut)

    return (
        df, rest_map, mvc_map,
        np.array(feat_rows, dtype=np.float32),
        np.array(seq_list, dtype=np.float32),
        np.array(y_volt_list, dtype=np.float32),
        np.array(cond_list, dtype=object),
        np.array(zone_list, dtype=object),
        np.array(sid_list, dtype=np.int32),
        np.array(is_test, dtype=bool),
    )


def train_dl_model(X_seq_tr, yz_tr, yv_tr, X_seq_te, yz_te, yv_te, epochs=55, seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DualHeadCNNBiLSTM(in_channels=2, num_classes=len(ZONE_ORDER))
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    ce_fn = nn.CrossEntropyLoss()
    mse_fn = nn.MSELoss()

    ds = TensorDataset(torch.from_numpy(X_seq_tr), torch.from_numpy(yz_tr).long(), torch.from_numpy(yv_tr))
    loader = DataLoader(ds, batch_size=64, shuffle=True)
    X_te_t = torch.from_numpy(X_seq_te)

    for _ in range(epochs):
        model.train()
        for bx, by_c, by_v in loader:
            optimizer.zero_grad()
            logits, v_pred = model(bx)
            loss = 0.4 * ce_fn(logits, by_c) + 0.6 * mse_fn(v_pred, by_v)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        logits_all, v_all = model(X_te_t)
    # Warm single-window timing
    x1 = X_te_t[:1]
    with torch.no_grad():
        for _ in range(20):
            _ = model(x1)
        t0 = time.perf_counter()
        for _ in range(500):
            _ = model(x1)
        inf_ms = ((time.perf_counter() - t0) / 500.0) * 1000.0
    return model, v_all.numpy(), logits_all.argmax(dim=1).numpy(), inf_ms


def eval_reg(y_true, y_pred):
    return {
        "R2_pct": round(float(r2_score(y_true, y_pred) * 100.0), 2),
        "MSE": round(float(mean_squared_error(y_true, y_pred)), 5),
        "MAE_V": round(float(mean_absolute_error(y_true, y_pred)), 4),
    }


def eval_cls(y_true, y_pred):
    return {
        "Acc_pct": round(float(accuracy_score(y_true, y_pred) * 100.0), 2),
        "Macro_F1_pct": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0), 2),
        "Macro_Prec_pct": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0) * 100.0), 2),
        "Macro_Rec_pct": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100.0), 2),
    }


def run_all_benchmarks():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    df_raw = pd.read_csv("dataset/master_10k_grasp_dataset.csv")
    df_raw = df_raw.dropna(subset=["Subject_ID", "Condition", "Load_ml", "EMG sensor reading", "Force sensor reading", "Output voltage (DC)"]).copy()

    cond_to_id = {c: i for i, c in enumerate(LOAD_ORDER)}
    zone_to_id = {z: i for i, z in enumerate(ZONE_ORDER)}

    # ------------------------------------------------------------------
    # 1. POOLED STRATIFIED 80/20 + 5-FOLD CV STD (Matches train_models.py)
    # ------------------------------------------------------------------
    df_p, rest_p, mvc_p, Xf_p, Xs_p, yv_p, yc_p, yz_p, sids_p, _ = build_windows(df_raw, 20, 5, fit_stats_on_train_only=False)
    yc_ids_p = np.array([cond_to_id[c] for c in yc_p], dtype=np.int64)
    yz_ids_p = np.array([zone_to_id[z] for z in yz_p], dtype=np.int64)

    tr_idx, te_idx = train_test_split(np.arange(len(Xf_p)), test_size=0.20, random_state=SEED, stratify=yc_ids_p)

    reg_defs = {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=10.0, gamma="scale")),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=SEED),
    }
    pooled_reg = {}
    for name, mdl in reg_defs.items():
        mdl.fit(Xf_p[tr_idx], yv_p[tr_idx])
        pred = mdl.predict(Xf_p[te_idx])
        # Warm single-window inference timing
        x1 = Xf_p[te_idx][:1]
        t0 = time.perf_counter()
        for _ in range(500):
            _ = mdl.predict(x1)
        inf_ms = ((time.perf_counter() - t0) / 500.0) * 1000.0

        cv = cross_validate(mdl, Xf_p, yv_p, cv=KFold(5, shuffle=True, random_state=SEED),
                            scoring=("r2", "neg_mean_squared_error"))
        res = eval_reg(yv_p[te_idx], pred)
        res["CV5_R2_mean"] = round(float(cv["test_r2"].mean() * 100.0), 2)
        res["CV5_R2_std"] = round(float(cv["test_r2"].std() * 100.0), 2)
        res["CV5_MSE_mean"] = round(float((-cv["test_neg_mean_squared_error"]).mean()), 5)
        res["CV5_MSE_std"] = round(float((-cv["test_neg_mean_squared_error"]).std()), 5)
        res["Infer_single_ms"] = round(float(inf_ms), 4)
        pooled_reg[name] = res

    dl_p, dl_vp, dl_cp, dl_ms_p = train_dl_model(Xs_p[tr_idx], yz_ids_p[tr_idx], yv_p[tr_idx], Xs_p[te_idx], yz_ids_p[te_idx], yv_p[te_idx])
    pooled_reg["1D-CNN + Bi-LSTM"] = {
        **eval_reg(yv_p[te_idx], dl_vp),
        "CV5_R2_mean": None, "CV5_R2_std": None,
        "CV5_MSE_mean": None, "CV5_MSE_std": None,
        "Infer_single_ms": round(float(dl_ms_p), 4),
    }

    rf_cls5_p = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_p[tr_idx], yc_ids_p[tr_idx])
    svm_cls5_p = make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale")).fit(Xf_p[tr_idx], yc_ids_p[tr_idx])
    rf_cls3_p = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_p[tr_idx], yz_ids_p[tr_idx])

    pred_c5_rf_p = rf_cls5_p.predict(Xf_p[te_idx])
    pred_c5_svm_p = svm_cls5_p.predict(Xf_p[te_idx])
    pred_c3_rf_p = rf_cls3_p.predict(Xf_p[te_idx])

    pooled_cls = {
        "SVM_5Load": eval_cls(yc_ids_p[te_idx], pred_c5_svm_p),
        "RF_5Load": eval_cls(yc_ids_p[te_idx], pred_c5_rf_p),
        "RF_3Zone": eval_cls(yz_ids_p[te_idx], pred_c3_rf_p),
        "CNN_BiLSTM_3Zone": eval_cls(yz_ids_p[te_idx], dl_cp),
    }

    # ------------------------------------------------------------------
    # 2. LEAKAGE-FREE CHRONOLOGICAL 80/20 (time_mask) BENCHMARK
    # ------------------------------------------------------------------
    df_c, rest_c, mvc_c, Xf_c, Xs_c, yv_c, yc_c, yz_c, sids_c, mask_te = build_windows(df_raw, 20, 5, fit_stats_on_train_only=True)
    yc_ids_c = np.array([cond_to_id[c] for c in yc_c], dtype=np.int64)
    yz_ids_c = np.array([zone_to_id[z] for z in yz_c], dtype=np.int64)
    mask_tr = ~mask_te

    chrono_reg = {}
    chrono_preds = {}
    for name, mdl in {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "SVR (RBF)": make_pipeline(StandardScaler(), SVR(C=10.0, gamma="scale")),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=SEED),
    }.items():
        mdl.fit(Xf_c[mask_tr], yv_c[mask_tr])
        pred = mdl.predict(Xf_c[mask_te])
        chrono_reg[name] = eval_reg(yv_c[mask_te], pred)
        chrono_preds[name] = pred
        if name == "Random Forest":
            rf_chrono_reg = mdl

    dl_c, dl_vc, dl_cc, dl_ms_c = train_dl_model(Xs_c[mask_tr], yz_ids_c[mask_tr], yv_c[mask_tr], Xs_c[mask_te], yz_ids_c[mask_te], yv_c[mask_te])
    chrono_reg["1D-CNN + Bi-LSTM"] = eval_reg(yv_c[mask_te], dl_vc)
    chrono_preds["1D-CNN + Bi-LSTM"] = dl_vc

    rf_cls5_c = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_c[mask_tr], yc_ids_c[mask_tr])
    svm_cls5_c = make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale")).fit(Xf_c[mask_tr], yc_ids_c[mask_tr])
    rf_cls3_c = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_c[mask_tr], yz_ids_c[mask_tr])

    pred_c5_rf_c = rf_cls5_c.predict(Xf_c[mask_te])
    pred_c5_svm_c = svm_cls5_c.predict(Xf_c[mask_te])
    pred_c3_rf_c = rf_cls3_c.predict(Xf_c[mask_te])

    chrono_cls = {
        "SVM_5Load": eval_cls(yc_ids_c[mask_te], pred_c5_svm_c),
        "RF_5Load": eval_cls(yc_ids_c[mask_te], pred_c5_rf_c),
        "RF_3Zone": eval_cls(yz_ids_c[mask_te], pred_c3_rf_c),
        "CNN_BiLSTM_3Zone": eval_cls(yz_ids_c[mask_te], dl_cc),
    }

    # ------------------------------------------------------------------
    # 3. LEAVE-ONE-SUBJECT-OUT (LOSO) CROSS-SUBJECT GENERALIZATION
    #    Comparing Uncalibrated Raw-Voltage vs. %MVC-Calibrated Inputs
    # ------------------------------------------------------------------
    # Uncalibrated subset: indices excluding MVC_norm-dependent features [0,1,3,4,5,6,7,8]
    uncal_idx = [0, 1, 3, 4, 5, 6, 7, 8]
    cal_idx = [2, 9, 10]  # Mean_MVC, Max_MVC, Min_MVC

    loso_results = {}
    for sid in sorted(np.unique(sids_p)):
        te_m = sids_p == sid
        tr_m = ~te_m

        # Uncalibrated RF (no %MVC)
        m_uncal_r = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xf_p[tr_m][:, uncal_idx], yv_p[tr_m])
        m_uncal_c = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_p[tr_m][:, uncal_idx], yz_ids_p[tr_m])
        # Calibrated RF (%MVC + full TD features)
        m_cal_r = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xf_p[tr_m], yv_p[tr_m])
        m_cal_c = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_p[tr_m], yz_ids_p[tr_m])
        # Pure %MVC-Normalized RF (only MVC features + normalized TD without raw voltage offset)
        mvc_only_idx = [2, 9, 10]
        m_mvc_r = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xf_p[tr_m][:, mvc_only_idx], yv_p[tr_m])
        m_mvc_c = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_p[tr_m][:, mvc_only_idx], yz_ids_p[tr_m])
        # CNN+BiLSTM LOSO (uses V_tare + MVC_norm sequence)
        _, dl_v_loso, dl_c_loso, _ = train_dl_model(Xs_p[tr_m], yz_ids_p[tr_m], yv_p[tr_m], Xs_p[te_m], yz_ids_p[te_m], yv_p[te_m], epochs=45)

        loso_results[f"Subject_{sid}"] = {
            "RF_Uncal_R2": eval_reg(yv_p[te_m], m_uncal_r.predict(Xf_p[te_m][:, uncal_idx]))["R2_pct"],
            "RF_Uncal_3Zone_Acc": eval_cls(yz_ids_p[te_m], m_uncal_c.predict(Xf_p[te_m][:, uncal_idx]))["Acc_pct"],
            "RF_Full_R2": eval_reg(yv_p[te_m], m_cal_r.predict(Xf_p[te_m]))["R2_pct"],
            "RF_Full_3Zone_Acc": eval_cls(yz_ids_p[te_m], m_cal_c.predict(Xf_p[te_m]))["Acc_pct"],
            "RF_MVC_Only_R2": eval_reg(yv_p[te_m], m_mvc_r.predict(Xf_p[te_m][:, mvc_only_idx]))["R2_pct"],
            "RF_MVC_Only_3Zone_Acc": eval_cls(yz_ids_p[te_m], m_mvc_c.predict(Xf_p[te_m][:, mvc_only_idx]))["Acc_pct"],
            "CNN_BiLSTM_R2": eval_reg(yv_p[te_m], dl_v_loso)["R2_pct"],
            "CNN_BiLSTM_3Zone_Acc": eval_cls(yz_ids_p[te_m], dl_c_loso)["Acc_pct"],
        }

    loso_mean = {
        k: round(float(np.mean([loso_results[s][k] for s in loso_results])), 2)
        for k in next(iter(loso_results.values())).keys()
    }
    loso_std = {
        k: round(float(np.std([loso_results[s][k] for s in loso_results])), 2)
        for k in next(iter(loso_results.values())).keys()
    }

    # ------------------------------------------------------------------
    # 4. ABLATION A: FEATURE-GROUP REMOVAL (Chronological & Pooled RF)
    # ------------------------------------------------------------------
    ablation_groups = {
        "Full Feature Set (11 dims)": list(range(11)),
        "w/o %MVC Scaling (Mean/Max/Min_MVC)": [0, 1, 3, 4, 5, 6, 7, 8],
        "w/o Raw & Tare Means/Std": [2, 3, 4, 5, 6, 7, 9, 10],
        "w/o Waveform Complexity (WL, ZC, SSC)": [0, 1, 2, 3, 4, 8, 9, 10],
        "w/o MAV & RMS Energy": [0, 1, 2, 5, 6, 7, 8, 9, 10],
        "%MVC Only (3 dims, LUT-compatible)": [2, 9, 10],
    }
    ablation_features = {}
    for label, cols in ablation_groups.items():
        r_p = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xf_p[tr_idx][:, cols], yv_p[tr_idx])
        c_p = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_p[tr_idx][:, cols], yc_ids_p[tr_idx])
        r_c = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xf_c[mask_tr][:, cols], yv_c[mask_tr])
        c_c = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_c[mask_tr][:, cols], yc_ids_c[mask_tr])
        ablation_features[label] = {
            "Dims": len(cols),
            "Pooled_R2": eval_reg(yv_p[te_idx], r_p.predict(Xf_p[te_idx][:, cols]))["R2_pct"],
            "Pooled_5Load_Acc": eval_cls(yc_ids_p[te_idx], c_p.predict(Xf_p[te_idx][:, cols]))["Acc_pct"],
            "Chrono_R2": eval_reg(yv_c[mask_te], r_c.predict(Xf_c[mask_te][:, cols]))["R2_pct"],
            "Chrono_5Load_Acc": eval_cls(yc_ids_c[mask_te], c_c.predict(Xf_c[mask_te][:, cols]))["Acc_pct"],
        }

    # ------------------------------------------------------------------
    # 5. ABLATION B: WINDOW LENGTH W SENSITIVITY (100, 150, 200, 300 ms)
    # ------------------------------------------------------------------
    ablation_windows = {}
    for wlen in [10, 15, 20, 30]:
        _, _, _, Xfw, _, yvw, ycw, yzw, _, m_te_w = build_windows(df_raw, wlen, 5, fit_stats_on_train_only=True)
        yc_w = np.array([cond_to_id[c] for c in ycw], dtype=np.int64)
        yz_w = np.array([zone_to_id[z] for z in yzw], dtype=np.int64)
        m_tr_w = ~m_te_w
        rf_rw = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xfw[m_tr_w], yvw[m_tr_w])
        rf_cw5 = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xfw[m_tr_w], yc_w[m_tr_w])
        rf_cw3 = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xfw[m_tr_w], yz_w[m_tr_w])
        ablation_windows[f"{wlen*10} ms ({wlen} samp)"] = {
            "Total_Windows": int(len(Xfw)),
            "Train_Windows": int(m_tr_w.sum()),
            "Test_Windows": int(m_te_w.sum()),
            "Chrono_RF_R2": eval_reg(yvw[m_te_w], rf_rw.predict(Xfw[m_te_w]))["R2_pct"],
            "Chrono_RF_5Load_Acc": eval_cls(yc_w[m_te_w], rf_cw5.predict(Xfw[m_te_w]))["Acc_pct"],
            "Chrono_RF_3Zone_Acc": eval_cls(yz_w[m_te_w], rf_cw3.predict(Xfw[m_te_w]))["Acc_pct"],
        }

    # ------------------------------------------------------------------
    # 6. FEATURE EXTRACTION & LUT LATENCY PROFILING
    # ------------------------------------------------------------------
    w_sample_raw = df_raw["Voltage_EMG (DC)"].to_numpy()[:20]
    w_sample_tare = w_sample_raw - 0.19
    w_sample_mvc = w_sample_tare / 0.30
    t0 = time.perf_counter()
    for _ in range(1000):
        _ = extract_features(w_sample_raw, w_sample_tare, w_sample_mvc)
    feat_ms = ((time.perf_counter() - t0) / 1000.0) * 1000.0

    with open("models/rf_mvc_live.pkl", "rb") as f:
        rf_mvc = pickle.load(f)
    grid = np.linspace(0.0, 1.0, 1001).reshape(-1, 1)
    lut = np.clip(0.7 * ((grid.ravel() ** 0.75) * 3.05) + 0.3 * rf_mvc.predict(grid), 0.0, 3.1)
    t0 = time.perf_counter()
    for k in range(10000):
        _ = lut[k % 1001]
    lut_ms = ((time.perf_counter() - t0) / 10000.0) * 1000.0

    dl_param_count = sum(p.numel() for p in dl_p.parameters())

    # ------------------------------------------------------------------
    # 7. PER-SUBJECT CHRONOLOGICAL + POOLED BENCHMARK
    # ------------------------------------------------------------------
    per_subj = {}
    for sid in sorted(np.unique(sids_p)):
        m_p = sids_p == sid
        Xp_s, yvp_s, ycp_s = Xf_p[m_p], yv_p[m_p], yc_ids_p[m_p]
        tr_s, te_s = train_test_split(np.arange(len(Xp_s)), test_size=0.20, random_state=SEED, stratify=ycp_s)
        mr_p = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xp_s[tr_s], yvp_s[tr_s])
        mc_p = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xp_s[tr_s], ycp_s[tr_s])

        m_c_tr = (sids_c == sid) & mask_tr
        m_c_te = (sids_c == sid) & mask_te
        mr_c = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xf_c[m_c_tr], yv_c[m_c_tr])
        mc_c = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_c[m_c_tr], yc_ids_c[m_c_tr])

        per_subj[f"Subject_{sid}"] = {
            "Pooled_R2": eval_reg(yvp_s[te_s], mr_p.predict(Xp_s[te_s]))["R2_pct"],
            "Pooled_5Load_Acc": eval_cls(ycp_s[te_s], mc_p.predict(Xp_s[te_s]))["Acc_pct"],
            "Chrono_R2": eval_reg(yv_c[m_c_te], mr_c.predict(Xf_c[m_c_te]))["R2_pct"],
            "Chrono_5Load_Acc": eval_cls(yc_ids_c[m_c_te], mc_c.predict(Xf_c[m_c_te]))["Acc_pct"],
        }

    # Save master summary JSON
    summary = {
        "dataset": {
            "total_rows": int(len(df_raw)),
            "subjects": 4,
            "loads": LOAD_ORDER,
            "pooled_windows": int(len(Xf_p)),
            "pooled_train": int(len(tr_idx)),
            "pooled_test": int(len(te_idx)),
            "chrono_windows": int(len(Xf_c)),
            "chrono_train": int(mask_tr.sum()),
            "chrono_test": int(mask_te.sum()),
        },
        "dl_params": int(dl_param_count),
        "timing_ms": {
            "uart_sample_interval_ms": 10.0,
            "window_hop_ms": 50.0,
            "td_feature_extract_ms": round(float(feat_ms), 4),
            "lut_lookup_ms": round(float(lut_ms), 5),
            "rf_reg_single_ms": pooled_reg["Random Forest"]["Infer_single_ms"],
            "svr_single_ms": pooled_reg["SVR (RBF)"]["Infer_single_ms"],
            "cnn_bilstm_single_ms": pooled_reg["1D-CNN + Bi-LSTM"]["Infer_single_ms"],
            "servo_alt_tick_ms": 12.0,
        },
        "pooled_regression": pooled_reg,
        "pooled_classification": pooled_cls,
        "chrono_regression": chrono_reg,
        "chrono_classification": chrono_cls,
        "per_subject": per_subj,
        "loso": {"per_subject": loso_results, "mean": loso_mean, "std": loso_std},
        "ablation_features": ablation_features,
        "ablation_windows": ablation_windows,
        "gini_importances": {FEATURE_NAMES[i]: round(float(v), 4) for i, v in enumerate(
            RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xf_p[tr_idx], yv_p[tr_idx]).feature_importances_
        )},
    }
    with open("paper_benchmarks_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("[+] Saved paper_benchmarks_summary.json")

    # ==================================================================
    # GENERATE ALL IEEE PUBLICATION FIGURES (Vector PDF + 600-DPI PNG)
    # ==================================================================
    generate_fig1_prototype_hero()
    generate_fig2_system_architecture(summary["timing_ms"]["cnn_bilstm_single_ms"])
    generate_fig3_signal_conditioning_psd(df_p)
    generate_fig4_cnn_bilstm_topology(dl_param_count, summary["timing_ms"]["cnn_bilstm_single_ms"])
    generate_fig5_model_comparison(summary)
    generate_fig6_actual_vs_predicted(yv_p[te_idx], RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xf_p[tr_idx], yv_p[tr_idx]).predict(Xf_p[te_idx]),
                                      yv_c[mask_te], chrono_preds["Random Forest"], summary)
    generate_fig7_confusion_matrices(yc_ids_p[te_idx], pred_c5_rf_p, yz_ids_p[te_idx], dl_cp,
                                     yc_ids_c[mask_te], pred_c5_rf_c, yz_ids_c[mask_te], dl_cc, summary)
    generate_fig8_subject_loso_and_features(summary)
    generate_fig9_video_sequence()
    generate_fig10_latency_breakdown(summary)
    generate_fig11_live_control_simulation(df_p, lut)
    print("[+] Generated all 11 vector PDF + 600-DPI PNG figures in paper_figures/")


def crop_pil(path, box_frac):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    x1, y1, x2, y2 = int(w * box_frac[0]), int(h * box_frac[1]), int(w * box_frac[2]), int(h * box_frac[3])
    return np.asarray(im.crop((x1, y1, x2, y2)))


def generate_fig1_prototype_hero():
    open_img = crop_pil("images and videos/open hand.jpeg", (0.04, 0.08, 0.96, 0.96))
    closed_img = crop_pil("images and videos/closed hand.jpeg", (0.04, 0.08, 0.96, 0.96))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75))
    ax1.imshow(open_img)
    ax1.set_title("(a) Rest / Full Extension ($S_1 = 30^\\circ, S_2 = 159^\\circ$)")
    ax1.axis("off")
    # Annotate key components cleanly
    h1, w1, _ = open_img.shape
    ax1.annotate("MyoWare sEMG\n(Flexor Belly, A0)", xy=(0.13*w1, 0.25*h1), xytext=(0.24*w1, 0.08*h1),
                 fontsize=6.5, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.2", fc=OI["blue"], ec="white", lw=0.7),
                 arrowprops=dict(arrowstyle="->", color="yellow", lw=1.2))
    ax1.annotate("2x SG90 Servos\n(Pins 9 & 10)", xy=(0.40*w1, 0.72*h1), xytext=(0.06*w1, 0.84*h1),
                 fontsize=6.5, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.2", fc=OI["dark"], ec="white", lw=0.7),
                 arrowprops=dict(arrowstyle="->", color="yellow", lw=1.2))
    ax1.annotate("Arduino Uno R3", xy=(0.68*w1, 0.14*h1), xytext=(0.62*w1, 0.03*h1),
                 fontsize=6.5, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.2", fc=OI["slate"], ec="white", lw=0.7),
                 arrowprops=dict(arrowstyle="->", color="yellow", lw=1.2))

    ax2.imshow(closed_img)
    ax2.set_title("(b) Power Fist Flexion ($S_1 = 140^\\circ, S_2 = 30^\\circ$)")
    ax2.axis("off")
    h2, w2, _ = closed_img.shape
    ax2.annotate("Ag/AgCl Electrodes\n(MID / END / REF)", xy=(0.16*w2, 0.28*h2), xytext=(0.25*w2, 0.10*h2),
                 fontsize=6.5, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.2", fc=OI["vermilion"], ec="white", lw=0.7),
                 arrowprops=dict(arrowstyle="->", color="yellow", lw=1.2))
    ax2.annotate("Coupled 5-Digit\nTendon Closure", xy=(0.79*w2, 0.74*h2), xytext=(0.56*w2, 0.88*h2),
                 fontsize=6.5, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.2", fc=OI["green"], ec="white", lw=0.7),
                 arrowprops=dict(arrowstyle="->", color="yellow", lw=1.2))

    plt.tight_layout(w_pad=0.8)
    save_ieee_fig(fig, "fig1_prototype_hero")


def draw_box(ax, x, y, w, h, title, body, fc="#F8FAFC", ec="#0F172A", hfc="#E2E8F0", tcol="#0F172A"):
    outer = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                           fc=fc, ec=ec, lw=1.0)
    ax.add_patch(outer)
    hh = min(4.3, h * 0.34)
    hdr = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.2,rounding_size=0.8",
                         fc=hfc, ec=ec, lw=0.7)
    ax.add_patch(hdr)
    ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=tcol)
    ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center",
            fontsize=6.5, color="#1E293B", linespacing=1.28)


def arrow(ax, x1, y1, x2, y2, col="#334155", ls="-", rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, ls=ls,
                                connectionstyle=f"arc3,rad={rad}", mutation_scale=9))


def generate_fig2_system_architecture(cnn_ms=0.95):
    fig, ax = plt.subplots(figsize=(7.16, 3.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    # Phase I Banner
    p1 = FancyBboxPatch((1.0, 31.0), 98.0, 23.0, boxstyle="round,pad=0.4,rounding_size=1.2",
                        fc="#F0F9FF", ec=OI["blue"], lw=1.0, ls="--")
    ax.add_patch(p1)
    ax.text(3.0, 52.3, "PHASE I: OFFLINE SUPERVISED ACQUISITION & MODEL TRAINING (10,000 RECORDS, 4 SUBJECTS)",
            fontsize=7.5, fontweight="bold", color=OI["blue"])

    draw_box(ax, 2.5, 33.5, 21.0, 16.0, "1. Dual-Sensor Rig",
             "MyoWare sEMG (A0)\n3x Ag/AgCl Pads\nRobu FSR + 1k$\\Omega$ Div. (A1)\nLoads: 0, 250–1000 ml",
             fc="white", ec=OI["blue"], hfc="#DBEAFE")
    draw_box(ax, 27.0, 33.5, 21.0, 16.0, "2. MCU Digitization",
             "Arduino Uno R3 (10-bit)\n$f_s$ = 100 Hz (10 ms)\nV = (ADC × 5.0) / 1023\n115200 Baud UART CSV",
             fc="white", ec=OI["blue"], hfc="#DBEAFE")
    draw_box(ax, 51.5, 33.5, 21.5, 16.0, "3. Conditioning & Features",
             "Listwise NaN Cleaning\n$V_{\\mathrm{tare}}$ & %MVC Scaling\n200 ms Win / 50 ms Hop\n11 TD Features / [20×2] Seq",
             fc="white", ec=OI["blue"], hfc="#DBEAFE")
    draw_box(ax, 76.5, 33.5, 21.0, 16.0, "4. Supervised Models",
             "RF Reg/Cls (200 Trees)\nSVR-RBF & Linear Reg\nDualHeadCNNBiLSTM\nPrecompute 1001-pt LUT",
             fc="white", ec=OI["blue"], hfc="#DBEAFE")

    arrow(ax, 23.9, 41.5, 26.6, 41.5, OI["blue"])
    arrow(ax, 48.4, 41.5, 51.1, 41.5, OI["blue"])
    arrow(ax, 73.4, 41.5, 76.1, 41.5, OI["blue"])

    # Phase II Banner
    p2 = FancyBboxPatch((1.0, 1.5), 98.0, 23.5, boxstyle="round,pad=0.4,rounding_size=1.2",
                        fc="#ECFDF5", ec=OI["green"], lw=1.0)
    ax.add_patch(p2)
    ax.text(3.0, 23.2, "PHASE II: ONLINE SENSORLESS PROPORTIONAL PROSTHETIC CONTROL (NO RUNTIME FSR)",
            fontsize=7.5, fontweight="bold", color=OI["green"])

    draw_box(ax, 2.5, 4.0, 21.0, 16.0, "5. Forearm sEMG Only",
             "MyoWare Env. (A0, 100 Hz)\n2.5s Rest Tare ($V_{\\mathrm{thresh}}$)\n2.5s Flex Span ($V_{\\mathrm{MVC}}$)\n150 ms Median Filter",
             fc="white", ec=OI["green"], hfc="#D1FAE5")
    draw_box(ax, 27.0, 4.0, 21.0, 16.0, "6. Real-Time Inference",
             f"Mode 1: Hybrid RF LUT\n  (<0.001 ms Lookup)\nMode 2: CNN+Bi-LSTM\n  ({cnn_ms:.2f} ms Warm CPU)",
             fc="white", ec=OI["green"], hfc="#D1FAE5")
    draw_box(ax, 51.5, 4.0, 21.5, 16.0, "7. Command Smoothing",
             "EMA ($\\alpha$ = 0.45)\nGrip Cmd G:0..100 (%)\nDeadband |$\\Delta G$| ≥ 2%\n115200 Baud Serial TX",
             fc="white", ec=OI["green"], hfc="#D1FAE5")
    draw_box(ax, 76.5, 4.0, 21.0, 16.0, "8. Anti-Brownout Hand",
             "2x SG90 Wrist Servos\nPin 9: Pinky/Ring (30–140°)\nPin 10: Thm/Idx/Mid (159–30°)\nAlt. 12 ms Tick, ≤2.5°/step",
             fc="white", ec=OI["green"], hfc="#D1FAE5")

    arrow(ax, 23.9, 12.0, 26.6, 12.0, OI["green"])
    arrow(ax, 48.4, 12.0, 51.1, 12.0, OI["green"])
    arrow(ax, 73.4, 12.0, 76.1, 12.0, OI["green"])

    # Clean orthogonal routing in the central gap (y = 26..30)
    ax.plot([87.0, 87.0, 37.5, 37.5], [33.1, 28.0, 28.0, 20.6],
            color=OI["vermilion"], lw=1.2, ls="--")
    arrow(ax, 37.5, 22.0, 37.5, 20.3, OI["vermilion"], ls="--")
    ax.text(62.2, 28.8, "Trained Weights & 1001-pt LUT Transfer", ha="center", va="bottom",
            fontsize=6.5, fontweight="bold", color=OI["vermilion"],
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

    ax.set_ylim(0, 56)

    save_ieee_fig(fig, "fig2_system_architecture")


def generate_fig3_signal_conditioning_psd(df_p):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.65))

    # Panel (a): Load-stratified ensemble mean +/- 1 SD across 2,500 samples (25 s)
    t_sec = np.arange(2500) / FS
    emg_mat = np.zeros((4, 2500))
    fsr_mat = np.zeros((4, 2500))
    for i, sid in enumerate([1, 2, 3, 4]):
        sub = df_p[df_p["Subject_ID"] == sid]
        emg_mat[i] = sub["MVC_norm"].to_numpy()[:2500] * 100.0
        fsr_mat[i] = sub["Output voltage (DC)"].to_numpy()[:2500]

    emg_m, emg_s = emg_mat.mean(axis=0), emg_mat.std(axis=0)
    fsr_m, fsr_s = fsr_mat.mean(axis=0), fsr_mat.std(axis=0)

    ax1_r = ax1.twinx()
    l1, = ax1.plot(t_sec, emg_m, color=OI["blue"], lw=1.0, label="sEMG (%MVC)")
    ax1.fill_between(t_sec, np.clip(emg_m - emg_s, -20, 150), np.clip(emg_m + emg_s, -20, 150),
                     color=OI["blue"], alpha=0.18)
    l2, = ax1_r.plot(t_sec, fsr_m, color=OI["vermilion"], lw=1.1, label="FSR Output (V)")
    ax1_r.fill_between(t_sec, np.clip(fsr_m - fsr_s, 0, 3.5), np.clip(fsr_m + fsr_s, 0, 3.5),
                       color=OI["vermilion"], alpha=0.16)

    block_labels = ["Rest", "250 ml", "500 ml", "750 ml", "1000 ml"]
    for k, lbl in enumerate(block_labels):
        if k > 0:
            ax1.axvline(k * 5.0, color=OI["slate"], ls=":", lw=0.8)
        ax1.text(k * 5.0 + 2.5, 114, lbl, ha="center", fontsize=6.4, fontweight="bold", color=OI["dark"])

    ax1.set_xlim(0, 25)
    ax1.set_ylim(-10, 146)
    ax1_r.set_ylim(-0.1, 3.85)
    ax1.set_xlabel("Protocol Time (s @ 100 Hz)")
    ax1.set_ylabel("Normalized sEMG (%MVC)", color=OI["blue"])
    ax1_r.set_ylabel("FSR Target Voltage (V DC)", color=OI["vermilion"])
    ax1.set_title("(a) Ensemble sEMG (%MVC) & Ground-Truth FSR ($N=4$)")
    ax1.grid(True, ls="--")
    ax1.legend([l1, l2], ["sEMG (%MVC ± 1σ)", "FSR Target (V ± 1σ)"], loc="upper left", ncol=2, fontsize=6.2)

    # Panel (b): 0-50 Hz Envelope Modulation PSD per load
    cond_colors = [
        ("Rest", "Rest (0 ml)", OI["slate"]),
        ("Bottle_250", "250 ml", OI["sky"]),
        ("Bottle_500", "500 ml", OI["green"]),
        ("Bottle_750", "750 ml", OI["amber"]),
        ("Bottle_1000", "1000 ml", OI["vermilion"]),
    ]
    for cond, lbl, col in cond_colors:
        psds = []
        for sid in [1, 2, 3, 4]:
            sig_v = df_p[(df_p["Subject_ID"] == sid) & (df_p["Condition"] == cond)]["V_tare"].to_numpy()
            freqs, pxx = signal.welch(sig_v, fs=FS, nperseg=256)
            psds.append(pxx)
        mean_psd = 10.0 * np.log10(np.mean(psds, axis=0) + 1e-12)
        ax2.plot(freqs, mean_psd, color=col, lw=1.2, label=lbl)

    ax2.axvline(50.0, color="black", ls="--", lw=0.8)
    ax2.set_xlim(0, 50)
    ax2.set_xlabel("Envelope Modulation Frequency (Hz, Nyquist = 50 Hz)")
    ax2.set_ylabel("Power Spectral Density (dB/Hz)")
    ax2.set_title("(b) 0–50 Hz sEMG Envelope PSD Across Load Levels")
    ax2.grid(True, ls="--")
    ax2.legend(loc="upper right", fontsize=6.5, ncol=2)

    plt.tight_layout()
    save_ieee_fig(fig, "fig3_signal_conditioning_psd")


def generate_fig4_cnn_bilstm_topology(dl_param_count, cnn_ms=0.95):
    fig, ax = plt.subplots(figsize=(7.16, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    draw_box(ax, 1.5, 7.5, 14.0, 22.0, "Input Tensor",
             "$X \\in \\mathbb{R}^{B \\times 20 \\times 2}$\nCh 1: $V_{\\mathrm{tare}}$ (V)\nCh 2: $\\mathrm{MVC}_{\\mathrm{norm}}$\n(200 ms @ 100 Hz)",
             fc="#F8FAFC", ec=OI["slate"], hfc="#E2E8F0")
    draw_box(ax, 17.8, 7.5, 18.2, 22.0, "1D-CNN Spatial",
             "Conv1D(2→32, k=3, p=1)\n+ BN + ReLU\nConv1D(32→64, k=3, p=1)\n+ BN + ReLU + Pool(2)\nDrop(0.15) → [B×10×64]",
             fc="#F0F9FF", ec=OI["blue"], hfc="#DBEAFE")
    draw_box(ax, 38.3, 7.5, 18.2, 22.0, "Bi-LSTM Temporal",
             "2-Layer Bi-LSTM\nInput=64, Hidden=48\nDropout=0.15\nLast Step $h_T = \\mathrm{out}[:,-1,:]$ \nOutput: [B × 96]",
             fc="#F5F3FF", ec=OI["purple"], hfc="#EDE9FE")
    draw_box(ax, 58.8, 7.5, 15.8, 22.0, "Shared Trunk",
             "Linear(96 → 64)\n+ ReLU\n+ Dropout(0.20)\nLatent $z \\in \\mathbb{R}^{B \\times 64}$",
             fc="#ECFDF5", ec=OI["green"], hfc="#D1FAE5")
    draw_box(ax, 77.8, 19.5, 20.8, 13.5, "Head 1: Grip Zone",
             "Linear(64 → 3)\nRest / Light-Med / Power\nLoss: 0.4 × CrossEntropy",
             fc="#FFF7ED", ec=OI["vermilion"], hfc="#FFEDD5")
    draw_box(ax, 77.8, 3.0, 20.8, 13.5, "Head 2: Force Voltage",
             "Linear(64 → 1)\nContinuous Servo V (DC)\nLoss: 0.6 × MSE",
             fc="#FEFCE8", ec=OI["amber"], hfc="#FEF3C7")

    arrow(ax, 15.8, 18.5, 17.5, 18.5)
    arrow(ax, 36.3, 18.5, 38.0, 18.5)
    arrow(ax, 56.8, 18.5, 58.5, 18.5)
    arrow(ax, 74.9, 21.0, 77.5, 25.5)
    arrow(ax, 74.9, 16.0, 77.5, 10.0)

    ax.text(50.0, 1.5, f"Dual-Head 1D-CNN + Bi-LSTM ({dl_param_count:,} params | Adam lr=1.5e-3 | CosineAnnealing 55 ep | {cnn_ms:.2f} ms warm CPU infer)",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=OI["dark"])

    save_ieee_fig(fig, "fig4_cnn_bilstm_topology")


SINGLE_COL_RC = {
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
}


def generate_fig5_model_comparison(summary):
    names = ["Linear\nReg.", "SVR\n(RBF)", "Random\nForest", "1D-CNN+\nBi-LSTM"]
    keys = ["Linear Regression", "SVR (RBF)", "Random Forest", "1D-CNN + Bi-LSTM"]

    r2_p = [summary["pooled_regression"][k]["R2_pct"] for k in keys]
    r2_c = [summary["chrono_regression"][k]["R2_pct"] for k in keys]
    r2_err = [summary["pooled_regression"][k]["CV5_R2_std"] or 0.0 for k in keys]

    mse_p = [summary["pooled_regression"][k]["MSE"] for k in keys]
    mse_c = [summary["chrono_regression"][k]["MSE"] for k in keys]
    mse_err = [summary["pooled_regression"][k]["CV5_MSE_std"] or 0.0 for k in keys]

    x = np.arange(len(names))
    w = 0.36

    with plt.rc_context(SINGLE_COL_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.15))
        b1 = ax1.bar(x - w / 2, r2_p, width=w, yerr=r2_err, capsize=3, color=OI["blue"], label="Pooled 80/20 (±5-fold SD)")
        b2 = ax1.bar(x + w / 2, r2_c, width=w, color=OI["green"], label="Chrono 80/20 (Leakage-Free)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(names)
        ax1.set_ylim(0, 128)
        ax1.set_ylabel("Force $R^2$ (%)")
        ax1.set_title("(a) Force $R^2$ (Higher Better)")
        ax1.grid(axis="y", ls="--")
        ax1.legend(loc="upper left", ncol=1, framealpha=0.92)
        for b, e in zip(b1, r2_err):
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + e + 2.0, f"{h:.1f}", ha="center", fontsize=8.0, fontweight="bold")
        for b in b2:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h:.1f}", ha="center", fontsize=8.0, fontweight="bold")

        b3 = ax2.bar(x - w / 2, mse_p, width=w, yerr=mse_err, capsize=3, color=OI["vermilion"], label="Pooled 80/20 (±5-fold SD)")
        b4 = ax2.bar(x + w / 2, mse_c, width=w, color=OI["amber"], label="Chrono 80/20 (Leakage-Free)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(names)
        ax2.set_ylim(0, max(max(mse_p), max(mse_c)) * 1.42)
        ax2.set_ylabel("MSE ($\mathrm{V}^2$)")
        ax2.set_title("(b) Force MSE (Lower Better)")
        ax2.grid(axis="y", ls="--")
        ax2.legend(loc="upper right", ncol=1, framealpha=0.92)
        for b, e in zip(b3, mse_err):
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + e + 0.015, f"{h:.3f}", ha="center", fontsize=7.5, fontweight="bold")
        for b in b4:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", fontsize=7.5, fontweight="bold")

        plt.tight_layout(w_pad=1.2)
        save_ieee_fig(fig, "fig5_model_comparison")


def generate_fig6_actual_vs_predicted(yp_true, yp_pred, yc_true, yc_pred, summary):
    with plt.rc_context(SINGLE_COL_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.05))

        ax1.scatter(yp_true, yp_pred, s=12, alpha=0.45, color=OI["blue"], edgecolors="none",
                    label=f"Pooled ($R^2={summary['pooled_regression']['Random Forest']['R2_pct']:.1f}\\%$)")
        ax1.scatter(yc_true, yc_pred, s=12, alpha=0.55, color=OI["green"], marker="^", edgecolors="none",
                    label=f"Chrono ($R^2={summary['chrono_regression']['Random Forest']['R2_pct']:.1f}\\%$)")
        lims = [0, 3.45]
        ax1.plot(lims, lims, "r--", lw=1.3, label="Ideal ($y=x$)")
        ax1.set_xlim(lims)
        ax1.set_ylim(lims)
        ax1.set_xlabel("Actual FSR Target (V)")
        ax1.set_ylabel("RF Predicted (V)")
        ax1.set_title("(a) RF Predicted vs. Target")
        ax1.grid(True, ls="--")
        ax1.legend(loc="upper left", framealpha=0.92)

        order = np.argsort(yc_true)
        ax2.plot(yc_true[order], color=OI["dark"], lw=1.5, label="Actual Target (FSR)")
        ax2.plot(yc_pred[order], color=OI["green"], lw=1.0, alpha=0.85, label="Chrono RF Pred.")
        ax2.set_ylim(-0.1, 3.55)
        ax2.set_xlabel("Sorted Test Windows")
        ax2.set_ylabel("Output Voltage (V)")
        ax2.set_title("(b) Chrono Load Tracking")
        ax2.grid(True, ls="--")
        ax2.legend(loc="upper left", framealpha=0.92)

        plt.tight_layout(w_pad=1.2)
        save_ieee_fig(fig, "fig6_actual_vs_predicted")


def plot_norm_cm(ax, cm, labels, title, cmap, cell_fontsize=8.2):
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    im = ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_norm[i, j]
            col = "white" if pct > 55 else "#0F172A"
            ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center",
                    fontsize=cell_fontsize, fontweight="bold", color=col)
    return im


def generate_fig7_confusion_matrices(y5_p, p5_p, y3_p, p3_p, y5_c, p5_c, y3_c, p3_c, summary):
    with plt.rc_context(SINGLE_COL_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.20))
        cm5 = confusion_matrix(y5_c, p5_c)
        plot_norm_cm(ax1, cm5, ["Rest", "250ml", "500ml", "750ml", "1000ml"],
                     f"(a) 5-Load RF (Acc={summary['chrono_classification']['RF_5Load']['Acc_pct']:.1f}%)",
                     "Blues", cell_fontsize=8.0)

        cm3 = confusion_matrix(y3_c, p3_c)
        plot_norm_cm(ax2, cm3, ["Rest", "Light/Med", "Power"],
                     f"(b) 3-Zone CNN-BiLSTM ({summary['chrono_classification']['CNN_BiLSTM_3Zone']['Acc_pct']:.1f}%)",
                     "Greens", cell_fontsize=9.2)

        plt.tight_layout(w_pad=1.4)
        save_ieee_fig(fig, "fig7_confusion_matrices")


def generate_fig8_subject_loso_and_features(summary):
    with plt.rc_context(SINGLE_COL_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.15))

        sids = [f"Subject_{i}" for i in [1, 2, 3, 4]]
        slbls = [f"S{i}" for i in [1, 2, 3, 4]]
        r2_p = [summary["per_subject"][s]["Pooled_R2"] for s in sids]
        r2_c = [summary["per_subject"][s]["Chrono_R2"] for s in sids]
        loso_full = [summary["loso"]["per_subject"][s]["RF_Full_3Zone_Acc"] for s in sids]
        loso_uncal = [summary["loso"]["per_subject"][s]["RF_Uncal_3Zone_Acc"] for s in sids]

        x = np.arange(4)
        w = 0.20
        ax1.bar(x - 1.5*w, r2_p, width=w, color=OI["blue"], label="Calib. Pooled $R^2$")
        ax1.bar(x - 0.5*w, r2_c, width=w, color=OI["green"], label="Calib. Chrono $R^2$")
        ax1.bar(x + 0.5*w, loso_full, width=w, color=OI["amber"], label="LOSO 11d 3-Z")
        ax1.bar(x + 1.5*w, loso_uncal, width=w, color=OI["vermilion"], label="LOSO 8d Uncal.")
        ax1.set_xticks(x)
        ax1.set_xticklabels(slbls)
        ax1.set_ylim(0, 142)
        ax1.set_ylabel("Score (%)")
        ax1.set_title("(a) Calib. vs. LOSO Transfer")
        ax1.grid(axis="y", ls="--")
        ax1.legend(loc="upper center", ncol=2, framealpha=0.92, columnspacing=0.8)

        imps = summary["gini_importances"]
        items = sorted(imps.items(), key=lambda kv: kv[1])
        f_names = [k for k, _ in items]
        f_vals = [v for _, v in items]
        ax2.barh(f_names, f_vals, color=OI["blue"], height=0.68)
        ax2.set_xlabel("RF Gini Importance")
        ax2.set_title("(b) Feature Importance")
        ax2.grid(axis="x", ls="--")
        for idx, val in enumerate(f_vals):
            ax2.text(val + 0.008, idx, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
        ax2.set_xlim(0, max(f_vals) * 1.25)

        plt.tight_layout(w_pad=1.2)
        save_ieee_fig(fig, "fig8_subject_loso_and_features")


def generate_fig9_video_sequence():
    cap = cv2.VideoCapture("images and videos/video demonstration.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    targets = [
        (1.0,  "(a) $t=1.0\\,\\mathrm{s}$: Rest / Open"),
        (4.5,  "(b) $t=4.5\\,\\mathrm{s}$: Flexion Onset"),
        (7.0,  "(c) $t=7.0\\,\\mathrm{s}$: Power Fist Hold 1"),
        (11.5, "(d) $t=11.5\\,\\mathrm{s}$: Extension Release"),
        (14.5, "(e) $t=14.5\\,\\mathrm{s}$: Repeat Fist Hold 2"),
        (27.0, "(f) $t=27.0\\,\\mathrm{s}$: Decay Hysteresis"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.65))
    for ax, (t_s, title) in zip(axes.flat, targets):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t_s * fps)))
        ok, frame = cap.read()
        if ok:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Crop tightly around forearm, prosthetic hand, and live waveform monitor
            h, w, _ = rgb.shape
            crop = rgb[int(0.02*h):int(0.98*h), int(0.00*w):int(0.68*w)]
            ax.imshow(crop)
        ax.set_title(title, fontsize=7.5)
        ax.axis("off")
    cap.release()
    plt.tight_layout(h_pad=0.6, w_pad=0.4)
    save_ieee_fig(fig, "fig9_video_sequence")


def generate_fig10_latency_breakdown(summary):
    t = summary["timing_ms"]
    modes = ["Hybrid RF\nLUT", "RF (11 TD\nFeatures)", "1D-CNN +\nBi-LSTM"]
    uart = np.array([t["uart_sample_interval_ms"]] * 3)
    hop = np.array([t["window_hop_ms"]] * 3)
    comp = np.array([
        t["lut_lookup_ms"],
        t["td_feature_extract_ms"] + t["rf_reg_single_ms"],
        t["cnn_bilstm_single_ms"],
    ])
    servo = np.array([t["servo_alt_tick_ms"]] * 3)

    x = np.arange(3)
    w = 0.48
    fig, ax = plt.subplots(figsize=(3.50, 2.55))
    ax.bar(x, uart, width=w, color=OI["slate"], label="UART Sample ($10\\,\\mathrm{ms}$)")
    ax.bar(x, hop, bottom=uart, width=w, color=OI["sky"], label="Sliding Hop ($50\\,\\mathrm{ms}$)")
    ax.bar(x, comp, bottom=uart + hop, width=w, color=OI["vermilion"], label="Features + AI Infer")
    ax.bar(x, servo, bottom=uart + hop + comp, width=w, color=OI["green"], label="Alt. Servo Tick ($12\\,\\mathrm{ms}$)")

    totals = uart + hop + comp + servo
    for idx, tot in enumerate(totals):
        ax.text(idx, tot + 1.5, f"{tot:.1f} ms\n(AI: {comp[idx]:.2f} ms)",
                ha="center", va="bottom", fontsize=6.0, fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.92))

    ax.axhline(100.0, color=OI["vermilion"], ls="--", lw=1.0, label="Optimal Limit ($100\\,\\mathrm{ms}$)")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylim(0, max(152.0, float(totals.max()) * 1.58))
    ax.set_ylabel("End-to-End Pipeline Latency (ms)")
    ax.set_title("Real-Time Processing & Control Budget")
    ax.grid(axis="y", ls="--")
    ax.legend(loc="upper center", fontsize=5.6, ncol=2, frameon=True)

    plt.tight_layout()
    save_ieee_fig(fig, "fig10_latency_breakdown")


def generate_fig11_live_control_simulation(df_p, lut):
    # Reconstruct live_prosthetic_demo.py Hybrid LUT + EMA control trajectory over real Subject 1 sequence
    sub1 = df_p[df_p["Subject_ID"] == 1].reset_index(drop=True)
    v_emg = sub1["Voltage_EMG (DC)"].to_numpy()
    v_fsr = sub1["Output voltage (DC)"].to_numpy()
    v_rest = 0.1908
    v_thresh = v_rest + 0.035
    v_mvc = 0.4741

    pred_v = np.zeros_like(v_emg)
    grip_pct = np.zeros_like(v_emg)
    smooth = 0.0
    for i in range(len(v_emg)):
        if i < 14:
            pred_v[i] = 0.0
        else:
            w = v_emg[i - 14:i + 1]
            v_med = float(np.median(w))
            mvc_pct = float(np.clip((v_med - v_thresh) / max(0.05, v_mvc - v_thresh), 0.0, 1.0))
            if mvc_pct <= 0.04:
                pv = 0.0
                tgt = 0.0
            else:
                pv = float(lut[int(round(mvc_pct * 1000))])
                tgt = float(np.clip((pv / 2.65) * 100.0, 8.0, 100.0))
            smooth = 0.55 * smooth + 0.45 * tgt
            pred_v[i] = pv
            grip_pct[i] = smooth

    cal_path = os.path.join("models", "hand_calibration.json")
    if os.path.exists(cal_path):
        with open(cal_path, "r", encoding="utf-8") as cf:
            cal = json.load(cf)
    else:
        cal = {"open1": 30, "close1": 140, "open2": 159, "close2": 30}

    theta1 = cal["open1"] + (grip_pct / 100.0) * (cal["close1"] - cal["open1"])
    theta2 = cal["open2"] + (grip_pct / 100.0) * (cal["close2"] - cal["open2"])

    t_sec = np.arange(len(v_emg)) / FS
    with plt.rc_context(SINGLE_COL_RC):
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(7.16, 3.85), sharex=True)
        ax1.plot(t_sec, v_emg, color=OI["blue"], lw=1.0, label="Forearm sEMG (V)")
        ax1.axhline(v_thresh, color=OI["green"], ls="--", lw=1.0, label=f"Cutoff ({v_thresh:.2f} V)")
        ax1.axhline(v_mvc, color=OI["vermilion"], ls="--", lw=1.0, label=f"95% MVC ({v_mvc:.2f} V)")
        ax1.set_ylim(0.10, max(v_emg.max() * 1.35, 0.75))
        ax1.set_ylabel("sEMG (V)")
        ax1.set_title("Closed-Loop Replay: Subject 1 Trace (live_prosthetic_demo.py)")
        ax1.grid(True, ls="--")
        ax1.legend(loc="upper left", ncol=3, framealpha=0.92, columnspacing=0.9)

        ax2.plot(t_sec, v_fsr, color=OI["dark"], lw=1.1, alpha=0.85, label="Ground-Truth FSR (V)")
        ax2.plot(t_sec, pred_v, color=OI["green"], lw=1.1, label="Hybrid RF LUT Pred. (V)")
        ax2.set_ylim(-0.15, max(v_fsr.max(), pred_v.max()) * 1.32)
        ax2.set_ylabel("Force (V)")
        ax2.grid(True, ls="--")
        ax2.legend(loc="upper left", ncol=2, framealpha=0.92)

        ax3.plot(t_sec, theta1, color=OI["blue"], lw=1.1,
                 label=f"$\\theta_1$ Ring/Pinky ({cal['open1']}°→{cal['close1']}°)")
        ax3.plot(t_sec, theta2, color=OI["purple"], lw=1.1, ls="-.",
                 label=f"$\\theta_2$ Thm/Idx/Mid ({cal['open2']}°→{cal['close2']}°)")
        ax3.set_ylim(15, 245)
        ax3.set_yticks([30, 90, 150])
        ax3.set_ylabel("Servo (°)")
        ax3.set_xlabel("Time (s @ 100 Hz: Rest → 250 → 500 → 750 → 1000 ml)")
        ax3.grid(True, ls="--")
        ax3.legend(loc="upper left", ncol=2, framealpha=0.92, columnspacing=0.9)

        plt.tight_layout(h_pad=0.5)
        save_ieee_fig(fig, "fig11_live_control_simulation")


if __name__ == "__main__":
    import sys
    if "--fast-figs" in sys.argv:
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        with open("paper_benchmarks_summary.json", "r", encoding="utf-8") as f:
            summary = json.load(f)
        df_raw = pd.read_csv("dataset/master_10k_grasp_dataset.csv").dropna(
            subset=["Subject_ID", "Condition", "Load_ml", "EMG sensor reading", "Force sensor reading", "Output voltage (DC)"]
        ).copy()
        cond_to_id = {c: i for i, c in enumerate(LOAD_ORDER)}
        zone_to_id = {z: i for i, z in enumerate(ZONE_ORDER)}

        df_p, _, _, Xf_p, Xs_p, yv_p, yc_p, yz_p, _, _ = build_windows(df_raw, 20, 5, fit_stats_on_train_only=False)
        yc_ids_p = np.array([cond_to_id[c] for c in yc_p], dtype=np.int64)
        yz_ids_p = np.array([zone_to_id[z] for z in yz_p], dtype=np.int64)
        tr_idx, te_idx = train_test_split(np.arange(len(Xf_p)), test_size=0.20, random_state=SEED, stratify=yc_ids_p)

        df_c, _, _, Xf_c, Xs_c, yv_c, yc_c, yz_c, _, mask_te = build_windows(df_raw, 20, 5, fit_stats_on_train_only=True)
        yc_ids_c = np.array([cond_to_id[c] for c in yc_c], dtype=np.int64)
        yz_ids_c = np.array([zone_to_id[z] for z in yz_c], dtype=np.int64)
        mask_tr = ~mask_te

        # Fit exact deterministic RF + CNN-BiLSTM chronological/pooled predictors for figs 6, 7, 11
        pred_rf_p = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xf_p[tr_idx], yv_p[tr_idx]).predict(Xf_p[te_idx])
        pred_rf_c = RandomForestRegressor(n_estimators=200, random_state=SEED).fit(Xf_c[mask_tr], yv_c[mask_tr]).predict(Xf_c[mask_te])
        pred_c5_rf_p = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_p[tr_idx], yc_ids_p[tr_idx]).predict(Xf_p[te_idx])
        pred_c5_rf_c = RandomForestClassifier(n_estimators=200, random_state=SEED).fit(Xf_c[mask_tr], yc_ids_c[mask_tr]).predict(Xf_c[mask_te])

        _, _, dl_cp, _ = train_dl_model(Xs_p[tr_idx], yz_ids_p[tr_idx], yv_p[tr_idx], Xs_p[te_idx], yz_ids_p[te_idx], yv_p[te_idx])
        _, _, dl_cc, _ = train_dl_model(Xs_c[mask_tr], yz_ids_c[mask_tr], yv_c[mask_tr], Xs_c[mask_te], yz_ids_c[mask_te], yv_c[mask_te])

        with open("models/rf_mvc_live.pkl", "rb") as f:
            rf_mvc = pickle.load(f)
        grid = np.linspace(0.0, 1.0, 1001).reshape(-1, 1)
        lut = np.clip(0.7 * ((grid.ravel() ** 0.75) * 3.05) + 0.3 * rf_mvc.predict(grid), 0.0, 3.1)

        generate_fig2_system_architecture(summary["timing_ms"]["cnn_bilstm_single_ms"])
        generate_fig3_signal_conditioning_psd(df_p)
        generate_fig4_cnn_bilstm_topology(summary["dl_params"], summary["timing_ms"]["cnn_bilstm_single_ms"])
        generate_fig5_model_comparison(summary)
        generate_fig6_actual_vs_predicted(yv_p[te_idx], pred_rf_p, yv_c[mask_te], pred_rf_c, summary)
        generate_fig7_confusion_matrices(yc_ids_p[te_idx], pred_c5_rf_p, yz_ids_p[te_idx], dl_cp,
                                         yc_ids_c[mask_te], pred_c5_rf_c, yz_ids_c[mask_te], dl_cc, summary)
        generate_fig8_subject_loso_and_features(summary)
        generate_fig10_latency_breakdown(summary)
        generate_fig11_live_control_simulation(df_p, lut)
        print("[+] Polished figures (incl. single-col figs 5,6,7,8,11) regenerated cleanly.")
    else:
        run_all_benchmarks()
