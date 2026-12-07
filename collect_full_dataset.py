"""
================================================================================
Project : Electromyography Based Prosthetic Limb Control using AI
Module  : Guided Multi-Subject & Multi-Load Dataset Collector (10,000 Target)
Reference: Ghildiyal et al. (JMET 2022) - 4 Subjects x 2,500 Samples
================================================================================
Collects 500 samples (5 seconds @ 100 Hz) for each of 5 load levels per subject:
  1. Rest (0 ml / No Touch)
  2. 250 ml Bottle (Light Grip)
  3. 500 ml Bottle (Medium Grip)
  4. 750 ml Bottle (Firm Grip)
  5. 1000 ml Bottle (Heavy Grip)
Total per subject = 2,500 real records (~25 seconds of active holding).
Automatically builds:
  - dataset/subject_<ID>_grasp.csv
  - dataset/master_10k_grasp_dataset.csv (combined multi-subject dataset)
  - dataset/subject_<ID>_summary.png (verification plot)
================================================================================
"""

import os
import sys
import time
import re
import subprocess
from datetime import datetime
import serial
import serial.tools.list_ports
import pandas as pd

try:
    import winsound
    def beep_ready(): winsound.Beep(880, 140)
    def beep_start(): winsound.Beep(1600, 260)
    def beep_stop():  winsound.Beep(520, 220)
except Exception:
    def beep_ready(): pass
    def beep_start(): pass
    def beep_stop():  pass

CONDITIONS = [
    {"name": "Rest",       "load_ml": 0,    "samples": 500, "guide": "Relax forearm on table, DO NOT touch FSR pad"},
    {"name": "Bottle_250", "load_ml": 250,  "samples": 500, "guide": "Hold & lift 250 ml bottle (light grip on FSR)"},
    {"name": "Bottle_500", "load_ml": 500,  "samples": 500, "guide": "Hold & lift 500 ml bottle (medium grip on FSR)"},
    {"name": "Bottle_750", "load_ml": 750,  "samples": 500, "guide": "Hold & lift 750 ml bottle (firm grip on FSR)"},
    {"name": "Bottle_1000","load_ml": 1000, "samples": 500, "guide": "Hold & lift 1000 ml bottle (strong grip on FSR)"},
]

LINE_PATTERN = re.compile(r"EMG:\s*(\d+)\s+FSR:\s*(\d+)")


def free_serial_port():
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/F", "/IM", "serial-monitor.exe"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        except Exception:
            pass


def find_arduino_port():
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("[!] No serial ports found! Check USB cable and close Arduino Serial Plotter.")
        return None
    for p in ports:
        if "arduino" in (p.description or "").lower():
            print(f"[+] Auto-selected Arduino port: {p.device} ({p.description})")
            return p.device
    if len(ports) == 1:
        print(f"[+] Using port: {ports[0].device} ({ports[0].description})")
        return ports[0].device
    print("\nAvailable COM Ports:")
    for idx, p in enumerate(ports, 1):
        print(f"  [{idx}] {p.device} - {p.description}")
    choice = input("Select port number [Default 1]: ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(ports):
        return ports[int(choice) - 1].device
    return ports[0].device


def parse_line(raw_line):
    m = LINE_PATTERN.search(raw_line)
    if m:
        return int(m.group(1)), int(m.group(2))
    # Fallback comma/space parsing
    parts = [p for p in re.split(r"[\s,]+", raw_line.replace("EMG:", "").replace("FSR:", "").strip()) if p]
    if len(parts) >= 2:
        try:
            return int(float(parts[0])), int(float(parts[1]))
        except ValueError:
            return None
    return None


def save_summary_plot(df_subj, out_png, subject_id):
    try:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        x = range(len(df_subj))
        ax1.plot(x, df_subj["EMG sensor reading"], color="#1d4ed8", lw=0.9, label="sEMG (ADC)")
        ax1.set_ylabel("EMG (0-1023)")
        ax1.set_title(f"Subject {subject_id}: 2,500-Sample Real EMG & Force Acquisition")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(loc="upper right")

        ax2.plot(x, df_subj["Force sensor reading"], color="#ea580c", lw=0.9, label="FSR Force (ADC)")
        ax2.set_ylabel("FSR Force (0-1023)")
        ax2.set_xlabel("Sample Index (100 Hz = 100 samples/sec)")
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(loc="upper right")

        # Mark block boundaries
        offset = 0
        for cond in CONDITIONS:
            ax1.axvline(offset, color="#64748b", ls=":", lw=0.9)
            ax2.axvline(offset, color="#64748b", ls=":", lw=0.9)
            ax1.text(offset + 20, ax1.get_ylim()[1] * 0.90, cond["name"], fontsize=8, color="#334155")
            offset += cond["samples"]

        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
        print(f"[+] Verification plot saved: {out_png}")
    except Exception as e:
        print(f"[!] Could not save plot: {e}")


def main():
    print("=" * 72)
    print("  GUIDED MULTI-SUBJECT EMG + FSR DATASET COLLECTOR (2,500 / SUBJECT)  ")
    print("=" * 72)

    free_serial_port()
    port_name = find_arduino_port()
    if not port_name:
        return

    subj_input = input("\nEnter Subject ID (1, 2, 3, or 4) [Default: 1]: ").strip()
    subject_id = int(subj_input) if subj_input.isdigit() else 1

    try:
        ser = serial.Serial(port_name, 115200, timeout=1.0)
        time.sleep(2.0)  # Arduino reset settle
        ser.reset_input_buffer()
    except Exception as e:
        print(f"[!] Failed to open {port_name}: {e}")
        print("    Make sure Arduino IDE Serial Plotter/Monitor is CLOSED.")
        return

    records = []
    start_ts = time.time()

    try:
        for idx, cond in enumerate(CONDITIONS, 1):
            print("\n" + "-" * 72)
            print(f"STEP {idx}/{len(CONDITIONS)}: {cond['name']} ({cond['load_ml']} ml) -> {cond['samples']} samples (~{cond['samples']//100}s)")
            print(f"ACTION   : {cond['guide']}")
            input(">>> Get into position, then press [ENTER] to start 5-sec recording... <<<")

            for sec in (2, 1):
                beep_ready()
                print(f"  Starting in {sec}...", end="\r", flush=True)
                time.sleep(0.8)

            beep_start()
            print(f"\n[+] RECORDING {cond['name']} NOW! Hold steady...")
            ser.reset_input_buffer()
            # Discard partial first line
            ser.readline()

            block_count = 0
            empty_reads = 0
            while block_count < cond["samples"]:
                try:
                    raw = ser.readline().decode("utf-8", errors="ignore").strip()
                except Exception:
                    raw = ""
                    empty_reads = 3

                if not raw:
                    empty_reads += 1
                    if empty_reads >= 3:
                        print("\n[!] Serial paused (USB cable moved?). Reconnecting...")
                        try:
                            ser.close()
                        except Exception:
                            pass
                        time.sleep(1.0)
                        try:
                            ser = serial.Serial(port_name, 115200, timeout=1.0)
                            time.sleep(2.0)
                            ser.reset_input_buffer()
                            ser.readline()
                            empty_reads = 0
                            print("[+] Reconnected! Resuming recording...")
                        except Exception as re_err:
                            print(f"[!] Waiting for {port_name}... ({re_err})")
                            time.sleep(1.5)
                    continue
                empty_reads = 0
                parsed = parse_line(raw)
                if not parsed:
                    continue
                emg_adc, fsr_adc = parsed
                if not (0 <= emg_adc <= 1023 and 0 <= fsr_adc <= 1023):
                    continue

                v_emg = round((emg_adc * 5.0) / 1023.0, 4)
                v_fsr = round((fsr_adc * 5.0) / 1023.0, 4)
                elapsed_ms = int((time.time() - start_ts) * 1000)

                records.append({
                    "Timestamp_ms": elapsed_ms,
                    "Subject_ID": subject_id,
                    "Condition": cond["name"],
                    "Load_ml": cond["load_ml"],
                    "EMG sensor reading": float(emg_adc),
                    "Force sensor reading": float(fsr_adc),
                    "Voltage_EMG (DC)": v_emg,
                    "Output voltage (DC)": v_fsr,
                })
                block_count += 1

                if block_count % 25 == 0:
                    pct = (block_count / cond["samples"]) * 100
                    print(f"  [{pct:5.1f}%] {block_count}/{cond['samples']} | EMG: {emg_adc:4d} ({v_emg:.2f}V) | FSR: {fsr_adc:4d} ({v_fsr:.2f}V)", end="\r", flush=True)

            beep_stop()
            print(f"\n[OK] Completed {cond['name']} ({block_count} samples).")

    except KeyboardInterrupt:
        print("\n[!] Stopped early by user.")
    finally:
        ser.close()

    if not records:
        print("[!] No records collected.")
        return

    os.makedirs("dataset", exist_ok=True)
    df_subj = pd.DataFrame(records)
    df_subj.insert(0, "S. No.", range(1, len(df_subj) + 1))

    subj_csv = os.path.join("dataset", f"subject_{subject_id}_grasp.csv")
    df_subj.to_csv(subj_csv, index=False)

    master_csv = os.path.join("dataset", "master_10k_grasp_dataset.csv")
    if os.path.exists(master_csv):
        df_prev = pd.read_csv(master_csv)
        if "S. No." in df_prev.columns:
            df_prev = df_prev.drop(columns=["S. No."])
        df_prev = df_prev[df_prev["Subject_ID"] != subject_id]
        df_master = pd.concat([df_prev, df_subj.drop(columns=["S. No."])], ignore_index=True)
    else:
        df_master = df_subj.drop(columns=["S. No."]).copy()

    df_master.insert(0, "S. No.", range(1, len(df_master) + 1))
    df_master.to_csv(master_csv, index=False)

    # Save exact paper Table 1 4-column version as well
    table1_full = os.path.join("dataset", "Table1_Full_Dataset.csv")
    df_t1 = pd.DataFrame({
        "S. No.": df_master["S. No."],
        "EMG sensor reading": df_master["EMG sensor reading"],
        "Force sensor reading": df_master["Force sensor reading"],
        "Output voltage (DC)": df_master["Output voltage (DC)"].round(2),
    })
    df_t1.to_csv(table1_full, index=False)

    print("\n" + "=" * 72)
    print(f" SUBJECT {subject_id} SAVED: {subj_csv} ({len(df_subj):,} rows)")
    print(f" MASTER DATASET   : {master_csv} ({len(df_master):,} total rows)")
    print(f" Subjects present : {sorted(df_master['Subject_ID'].unique().tolist())}")
    print("\nSummary by Load Condition (Subject " + str(subject_id) + "):")
    print(df_subj.groupby(["Condition", "Load_ml"])[["EMG sensor reading", "Force sensor reading", "Output voltage (DC)"]].mean().round(2))
    print("=" * 72)

    out_png = os.path.join("dataset", f"subject_{subject_id}_summary.png")
    save_summary_plot(df_subj, out_png, subject_id)


if __name__ == "__main__":
    main()
