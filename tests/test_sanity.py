"""Artifact, Dataset, Firmware & Benchmark Sanity Tests (No Hardware Required)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_master_dataset_integrity() -> None:
    df = pd.read_csv(ROOT / "dataset" / "master_10k_grasp_dataset.csv")
    assert len(df) == 10000
    assert int(df.isna().sum().sum()) == 0
    assert df["Subject_ID"].value_counts().to_dict() == {1: 2500, 2: 2500, 3: 2500, 4: 2500}
    assert sorted(df["Condition"].unique().tolist()) == sorted(
        ["Rest", "Bottle_250", "Bottle_500", "Bottle_750", "Bottle_1000"]
    )
    assert all(cnt == 2000 for cnt in df["Condition"].value_counts().values)


def test_benchmark_summary_metrics_and_latency_budget() -> None:
    summary = json.loads((ROOT / "paper_benchmarks_summary.json").read_text(encoding="utf-8"))
    assert summary["dataset"]["total_rows"] == 10000
    assert summary["dataset"]["pooled_windows"] == 1880
    assert summary["dataset"]["chrono_windows"] == 1880
    assert summary["dataset"]["chrono_train"] == 1540
    assert summary["dataset"]["chrono_test"] == 340
    assert summary["dl_params"] == 112932

    dl_chrono = summary["chrono_classification"]["CNN_BiLSTM_3Zone"]
    assert dl_chrono["Acc_pct"] == 94.71
    assert dl_chrono["Macro_F1_pct"] == 94.0

    t = summary["timing_ms"]
    mode1_lut_ms = t["uart_sample_interval_ms"] + t["window_hop_ms"] + t["lut_lookup_ms"] + t["servo_alt_tick_ms"]
    mode2_dl_ms = t["uart_sample_interval_ms"] + t["window_hop_ms"] + t["cnn_bilstm_single_ms"] + t["servo_alt_tick_ms"]
    assert round(mode1_lut_ms, 1) == 72.0
    assert round(mode2_dl_ms, 1) == 73.0
    assert mode1_lut_ms < 100.0 and mode2_dl_ms < 100.0


def test_firmware_alternating_pwm_constants() -> None:
    ino = (ROOT / "firmware" / "prosthetic_hand_control" / "prosthetic_hand_control.ino").read_text(encoding="utf-8")
    assert re.search(r"SAMPLE_INTERVAL_MS\s*=\s*10\b", ino)
    assert re.search(r"SERVO_STEP_MS\s*=\s*12\b", ino)
    assert "servoTurn" in ino


def test_recount_recording_windows():
    # Exercise the CSV and JSON, without loading model weights or running firmware.
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / 'tools' / 'verify_grip_results.py')],
                   cwd=root, check=True, timeout=60)
