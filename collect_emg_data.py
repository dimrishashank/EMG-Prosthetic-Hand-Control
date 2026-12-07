"""
================================================================================
Project : Electromyography Based Prosthetic Limb Control using AI
Module  : Interactive Real-Time Data Collection & Telemetry Logging
Target  : Compliant with SRS Table 2.1 Specification with Auto-Append
================================================================================
Schema:
    Timestamp_ms, Trial_ID, ADC_Raw_sEMG, Voltage_sEMG, ADC_Raw_FSR, Voltage_FSR, Movement_Class

Movement Classes:
    0: Rest (Relaxed Forearm)
    1: Open Hand (Full Extension)
    2: Fist (Power Grasp Clench)
    3: Pinch (Thumb & Index Finger Pinch on FSR)
================================================================================
"""

import sys
import time
import os
import glob
import argparse
import subprocess
from datetime import datetime
import serial
import serial.tools.list_ports
import pandas as pd
import numpy as np

# Audio cues for Windows
try:
    import winsound
    def beep_ready(): winsound.Beep(880, 150)
    def beep_start(): winsound.Beep(1760, 300)
    def beep_stop():  winsound.Beep(440, 250)
except Exception:
    def beep_ready(): pass
    def beep_start(): pass
    def beep_stop(): pass

GESTURES = [
    {"class": 0, "name": "REST",       "desc": "Arm relaxed on table, fingers resting naturally"},
    {"class": 1, "name": "OPEN HAND",  "desc": "Spread fingers and thumb wide open"},
    {"class": 2, "name": "FIST",       "desc": "Clench tight fist with all fingers"},
    {"class": 3, "name": "PINCH",      "desc": "Pinch thumb and index finger firmly against the FSR sensor"},
]

def free_serial_port():
    """Silently terminates background processes (like Arduino IDE's serial monitor) that lock COM ports."""
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/F", "/IM", "serial-monitor.exe"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        except Exception:
            pass

def scan_serial_ports():
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("[!] No serial ports detected! Please connect your Arduino Uno via USB.")
        return None
    print("\n--- Available Serial COM Ports ---")
    for i, p in enumerate(ports):
        print(f"  [{i+1}] {p.device} - {p.description}")
    return ports

def select_port(ports, preferred_port=None):
    if not ports:
        return None
    if preferred_port:
        for p in ports:
            if p.device.upper() == preferred_port.upper():
                print(f"[+] Using requested port: {p.device}")
                return p.device
    if len(ports) == 1:
        print(f"\n[+] Auto-selected sole port: {ports[0].device}")
        return ports[0].device
    while True:
        choice = input(f"\nEnter port number (1-{len(ports)}) [Default: 1]: ").strip()
        if not choice:
            return ports[0].device
        if choice.isdigit() and 1 <= int(choice) <= len(ports):
            return ports[int(choice)-1].device
        print("[!] Invalid selection, please try again.")

def adc_to_voltage(adc_val, vref=5.0):
    return round((float(adc_val) * vref) / 1023.0, 4)

def run_collection(args=None):
    print("=" * 70)
    print(" EMG & FSR MULTI-GESTURE DATA ACQUISITION & AUTO-APPEND PIPELINE ")
    print("=" * 70)

    # 1. Automatically free serial port in case Arduino IDE or background process is locking it
    free_serial_port()

    # 2. Select Serial Port
    ports = scan_serial_ports()
    port_name = select_port(ports, preferred_port=getattr(args, 'port', None))
    if not port_name:
        return

    baud_rate = 115200
    print(f"\n[+] Connecting to {port_name} at {baud_rate} baud...")

    try:
        ser = serial.Serial(port_name, baud_rate, timeout=1.0)
        time.sleep(2.0)  # Wait for Arduino auto-reset on serial open
        ser.reset_input_buffer()
        print("[+] Serial connection established successfully!")
    except Exception as e:
        print(f"[!] Error opening serial port {port_name}: {e}")
        return

    # Acquisition Protocol Settings
    trials_per_gesture = getattr(args, 'trials', 5) or 5
    hold_duration_sec = getattr(args, 'hold', 4.0) or 4.0
    rest_duration_sec = getattr(args, 'rest', 3.0) or 3.0
    auto_append = not getattr(args, 'no_append', False)

    total_trials = len(GESTURES) * trials_per_gesture
    print(f"\n[i] Protocol Configuration:")
    print(f"    - Classes           : {len(GESTURES)} (Rest, Open, Fist, Pinch)")
    print(f"    - Trials per Class  : {trials_per_gesture}")
    print(f"    - Total Trials      : {total_trials}")
    print(f"    - Contraction Hold  : {hold_duration_sec}s")
    print(f"    - Rest Pause        : {rest_duration_sec}s")
    print(f"    - Auto-Append Mode  : {'ENABLED (Adds automatically to master dataset)' if auto_append else 'DISABLED'}")
    print(f"    - Expected Samples  : ~{int(total_trials * hold_duration_sec * 100)} records (@ 100 Hz)")
    print("=" * 70)

    input("\n>>> Press [ENTER] to perform baseline sensor check & begin collection... <<< ")

    # Flush serial buffer
    ser.reset_input_buffer()

    dataset_records = []
    trial_counter = 1
    session_start_monotonic = time.time()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "dataset")
    os.makedirs(output_dir, exist_ok=True)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = os.path.join(output_dir, f"session_{timestamp_str}.csv")
    master_csv = os.path.join(output_dir, "master_emg_fsr_dataset.csv")

    try:
        for gesture in GESTURES:
            g_class = gesture["class"]
            g_name = gesture["name"]
            g_desc = gesture["desc"]

            print("\n" + "#" * 60)
            print(f"  TARGET GESTURE: [{g_class}] {g_name}")
            print(f"  ACTION        : {g_desc}")
            print("#" * 60)

            for t_idx in range(1, trials_per_gesture + 1):
                print(f"\n--- [Gesture: {g_name}] Trial {t_idx}/{trials_per_gesture} (Overall Trial {trial_counter}/{total_trials}) ---")
                
                # Countdown
                print("Get ready...")
                for sec in range(3, 0, -1):
                    beep_ready()
                    print(f"  Starting in {sec}...", end="\r", flush=True)
                    time.sleep(1.0)

                # Active Contraction Window
                print(f"\n>>> [HOLD NOW: {g_name.upper()}!] <<< (Recording {hold_duration_sec}s)")
                beep_start()

                trial_start = time.time()
                samples_in_trial = 0

                while (time.time() - trial_start) < hold_duration_sec:
                    if ser.in_waiting > 0:
                        try:
                            raw_line = ser.readline().decode('utf-8', errors='ignore').strip()
                            if not raw_line or raw_line.startswith('#'):
                                continue
                            clean_line = raw_line.replace('EMG:', '').replace('FSR:', '').replace('\t', ',').replace(' ', ',')
                            parts = [p.strip() for p in clean_line.split(',') if p.strip()]
                            
                            adc_emg, adc_fsr = None, None
                            if len(parts) == 3:
                                adc_emg = int(float(parts[1]))
                                adc_fsr = int(float(parts[2]))
                            elif len(parts) == 2:
                                adc_emg = int(float(parts[0]))
                                adc_fsr = int(float(parts[1]))

                            if adc_emg is not None and adc_fsr is not None:
                                if 0 <= adc_emg <= 1023 and 0 <= adc_fsr <= 1023:
                                    v_emg = adc_to_voltage(adc_emg)
                                    v_fsr = adc_to_voltage(adc_fsr)

                                    elapsed_ms = int((time.time() - session_start_monotonic) * 1000)

                                    record = {
                                        "Timestamp_ms": elapsed_ms,
                                        "Trial_ID": trial_counter,
                                        "ADC_Raw_sEMG": adc_emg,
                                        "Voltage_sEMG": v_emg,
                                        "ADC_Raw_FSR": adc_fsr,
                                        "Voltage_FSR": v_fsr,
                                        "Movement_Class": g_class
                                    }
                                    dataset_records.append(record)
                                    samples_in_trial += 1

                                    emg_bar = "█" * int(v_emg * 6)
                                    fsr_bar = "█" * int(v_fsr * 6)
                                    print(f"  EMG: {v_emg:.2f}V [{emg_bar:<30}] | FSR: {v_fsr:.2f}V [{fsr_bar:<15}]", end="\r", flush=True)
                        except Exception:
                            continue

                beep_stop()
                print(f"\n[✓] Trial {t_idx} complete! Logged {samples_in_trial} samples.")
                trial_counter += 1

                # Rest Period
                if not (gesture == GESTURES[-1] and t_idx == trials_per_gesture):
                    print(f"[~] Relax arm and rest for {rest_duration_sec}s to prevent muscle fatigue...")
                    time.sleep(rest_duration_sec)

    except KeyboardInterrupt:
        print("\n[!] Data collection interrupted by user.")
    finally:
        ser.close()
        print("\n[+] Serial port closed.")

    # 3. Process & Save Dataset
    if dataset_records:
        df_session = pd.DataFrame(dataset_records)
        df_session.to_csv(output_csv, index=False)

        print("\n" + "=" * 70)
        print(" SESSION DATA COLLECTION COMPLETE & SAVED ")
        print(f" Session File Target : {output_csv}")
        print(f" Session Rows Logged : {len(df_session):,}")
        print(" Session Class Distribution:")
        print(df_session["Movement_Class"].value_counts().sort_index())
        print(" Summary Voltage Statistics:")
        print(df_session.groupby("Movement_Class")[["Voltage_sEMG", "Voltage_FSR"]].agg(["mean", "max"]))
        print("=" * 70)

        # 4. Automatic Add-on (Append) to Master Dataset
        if auto_append:
            if os.path.exists(master_csv):
                try:
                    df_master_prev = pd.read_csv(master_csv)
                    max_trial = int(df_master_prev["Trial_ID"].max()) if "Trial_ID" in df_master_prev.columns else 0
                    df_session_adj = df_session.copy()
                    df_session_adj["Trial_ID"] += max_trial
                    df_master = pd.concat([df_master_prev, df_session_adj], ignore_index=True)
                except Exception as e:
                    print(f"[!] Warning reading existing master dataset: {e}")
                    df_master = df_session
            else:
                df_master = df_session

            df_master.to_csv(master_csv, index=False)

            print("\n" + "=" * 70)
            print(" [✓] AUTOMATIC DATASET ADD-ON (APPEND) COMPLETE ")
            print(f" [+] Master Dataset File  : {master_csv}")
            print(f" [+] Added in this Run    : {len(df_session):,} new rows")
            print(f" [+] Total Cumulative Rows: {len(df_master):,} rows")
            print("----------------------------------------------------------------------")
            print(" Cumulative Class Breakdown:")
            for c_id, g in enumerate(GESTURES):
                count = len(df_master[df_master["Movement_Class"] == c_id])
                print(f"   [{c_id}] {g['name']:<12}: {count:,} samples ({count/len(df_master)*100:.1f}%)")
            print("=" * 70)

            # Auto-update Table 1 paper dataset format
            try:
                from format_to_paper_dataset import convert_to_paper_format
                convert_to_paper_format(input_csv=master_csv)
            except Exception as e:
                pass

        # Plot summary of the session
        try:
            import matplotlib.pyplot as plt
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
            t_sec = df_session["Timestamp_ms"] / 1000.0

            ax1.plot(t_sec, df_session["Voltage_sEMG"], color='#1f77b4', lw=0.8, label="sEMG Voltage (V)")
            ax1.set_ylabel("sEMG Voltage (V)")
            ax1.grid(True, linestyle="--", alpha=0.5)
            ax1.set_ylim(-0.1, 5.2)
            ax1.legend(loc="upper right")
            ax1.set_title("Acquired sEMG Bio-potential & FSR Tactile Pressure Stream")

            ax2.plot(t_sec, df_session["Voltage_FSR"], color='#d62728', lw=0.8, label="FSR Tactile Voltage (V)")
            ax2.set_xlabel("Time (seconds)")
            ax2.set_ylabel("FSR Voltage (V)")
            ax2.grid(True, linestyle="--", alpha=0.5)
            ax2.set_ylim(-0.1, 5.2)
            ax2.legend(loc="upper right")

            plot_path = output_csv.replace(".csv", "_summary.png")
            plt.tight_layout()
            plt.savefig(plot_path, dpi=150)
            plt.close()
            print(f"[+] Summary graph saved: {plot_path}")
        except Exception as e:
            print(f"[!] Plot generation skipped: {e}")
    else:
        print("\n[!] No records captured. Please verify sensor wiring and baud rate.")

def main():
    parser = argparse.ArgumentParser(description="Multi-Gesture EMG & FSR Data Acquisition Pipeline with Auto-Append")
    parser.add_argument("--trials", type=int, default=5, help="Number of trials per gesture (default: 5)")
    parser.add_argument("--hold", type=float, default=4.0, help="Contraction hold duration in seconds (default: 4.0)")
    parser.add_argument("--rest", type=float, default=3.0, help="Rest duration in seconds (default: 3.0)")
    parser.add_argument("--port", type=str, default=None, help="Serial COM port (default: auto-detect)")
    parser.add_argument("--no-append", action="store_true", help="Disable automatic appending to master dataset")

    args, unknown = parser.parse_known_args()
    run_collection(args)

if __name__ == "__main__":
    main()
