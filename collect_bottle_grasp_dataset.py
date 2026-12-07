"""
================================================================================
Project : Electromyography Based Prosthetic Limb Control using AI
Module  : Continuous Grasp Data Collection (Reference: Ghildiyal et al., 2022)
Target  : Directly outputs Table 1 format (S. No., EMG, Force, Output voltage DC)
================================================================================
Paper Protocol:
  - Subject grasps an object/bottle with the FSR between their fingers and the surface.
  - Generates continuous simultaneous EMG (100-300) and Force (150-250) readings.
  - Automatically computes Output voltage (DC) = round((Force * 5.0) / 1023, 2).
================================================================================
"""

import sys
import time
import os
import serial
import serial.tools.list_ports
import pandas as pd
from datetime import datetime

def run_grasp_collection():
    print("=" * 70)
    print(" CONTINUOUS OBJECT GRASP DATASET ACQUISITION ")
    print("=" * 70)

    # Detect Arduino port
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("[!] No COM ports detected! Connect Arduino via USB.")
        return
    port_name = next((p.device for p in ports if "arduino" in (p.description or "").lower()), ports[0].device)
    print(f"[+] Using port: {port_name} (115200 baud)")

    try:
        ser = serial.Serial(port_name, 115200, timeout=1.0)
        time.sleep(2.0)
        ser.reset_input_buffer()
        print("[+] Serial connection ready!")
    except Exception as e:
        print(f"[!] Error opening {port_name}: {e}")
        return

    print("\n--- EXPERIMENTAL PROTOCOL ---")
    print("1. Place the black square FSR pad between your fingers and an object (like a bottle or cup).")
    print("2. You will hold the object with steady grasp pressure for the target duration.")
    print("3. Both EMG and Force will be recorded simultaneously to generate Table 1!")
    print("=" * 70)

    try:
        target_records_input = input("Enter target number of records to collect [Default: 2500]: ").strip()
        target_records = int(target_records_input) if target_records_input.isdigit() else 2500
    except Exception:
        target_records = 2500

    input(f"\n>>> Press [ENTER] to start grasping and record {target_records} samples... <<< ")

    ser.reset_input_buffer()
    records = []
    sample_idx = 1

    print(f"\n[+] RECORDING ACTIVE! Squeeze/hold the object with the FSR sensor...")

    try:
        while len(records) < target_records:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if not line or line.startswith('#'):
                    continue
                clean_line = line.replace('EMG:', '').replace('FSR:', '').replace('\t', ',').replace(' ', ',')
                parts = [p.strip() for p in clean_line.split(',') if p.strip()]

                adc_emg, adc_fsr = None, None
                if len(parts) >= 2:
                    try:
                        adc_emg = float(parts[0] if len(parts) == 2 else parts[1])
                        adc_fsr = float(parts[1] if len(parts) == 2 else parts[2])
                    except ValueError:
                        continue

                if adc_emg is not None and adc_fsr is not None:
                    # Output voltage (DC) = (Force * 5.0) / 1023.0 rounded to 2 decimals
                    v_dc = round((adc_fsr * 5.0) / 1023.0, 2)

                    records.append({
                        "S. No.": sample_idx,
                        "EMG sensor reading": round(adc_emg, 1),
                        "Force sensor reading": round(adc_fsr, 1),
                        "Output voltage (DC)": v_dc
                    })
                    sample_idx += 1

                    # Live console meter every 20 samples
                    if len(records) % 20 == 0:
                        pct = (len(records) / target_records) * 100
                        print(f"  [{pct:5.1f}%] Sample {len(records)}/{target_records} | EMG: {adc_emg:.1f} | Force: {adc_fsr:.1f} | Output V: {v_dc:.2f}V", end="\r", flush=True)

    except KeyboardInterrupt:
        print("\n[!] Collection halted by user.")
    finally:
        ser.close()

    if records:
        df = pd.DataFrame(records)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_dir = os.path.join(script_dir, "dataset")
        os.makedirs(dataset_dir, exist_ok=True)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_csv = os.path.join(dataset_dir, f"Table1_Grasp_Dataset_{timestamp_str}.csv")
        default_csv = os.path.join(dataset_dir, "Table1_Sample_Dataset.csv")

        df.to_csv(out_csv, index=False)
        df.to_csv(default_csv, index=False)

        print("\n\n" + "=" * 70)
        print(" DATASET SAVED IN EXACT RESEARCH PAPER TABLE 1 FORMAT ")
        print(f" Target File : {out_csv}")
        print(f" Master File : {default_csv}")
        print(f" Total Rows  : {len(df):,}")
        print("=" * 70)
        print("\n=== Table 1. Sample dataset of the proposed system (First 10 Rows) ===")
        print(df.head(10).to_string(index=False))

if __name__ == "__main__":
    run_grasp_collection()
