"""
================================================================================
Project : Electromyography Based Prosthetic Limb Control using AI
Module  : Dataset Formatter (4-Column Table 1 Schema)
================================================================================
Exact Schema:
    S. No. | EMG sensor reading | Force sensor reading | Output voltage (DC)
================================================================================
"""

import os
import glob
import pandas as pd
import numpy as np

def convert_to_paper_format(input_csv=None, output_csv=None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(script_dir, "dataset")

    if not input_csv:
        # Pick the latest session CSV
        csv_files = sorted(glob.glob(os.path.join(dataset_dir, "session_*.csv")))
        if not csv_files:
            print("[!] No session CSV files found in dataset directory!")
            return
        input_csv = csv_files[-1]

    if not output_csv:
        output_csv = os.path.join(dataset_dir, "Table1_Sample_Dataset.csv")

    print(f"[+] Reading source file: {input_csv}")
    df_raw = pd.read_csv(input_csv)

    # Map columns to exact Table 1 schema
    # Target Table 1 schema (Ghildiyal et al., 2022):
    #   S. No.                : Sequential integer index (1 to N)
    #   EMG sensor reading    : Float ADC count (e.g. 233.0)
    #   Force sensor reading  : Float ADC count (e.g. 185.0)
    #   Output voltage (DC)   : Force voltage in V rounded to 2 decimals ((Force * 5.0) / 1023)

    emg_vals = df_raw["ADC_Raw_sEMG"].astype(float)
    force_vals = df_raw["ADC_Raw_FSR"].astype(float)
    output_voltage = ((force_vals * 5.0) / 1023.0).round(2)

    df_paper = pd.DataFrame({
        "S. No.": range(1, len(df_raw) + 1),
        "EMG sensor reading": emg_vals,
        "Force sensor reading": force_vals,
        "Output voltage (DC)": output_voltage
    })

    # Save to CSV
    df_paper.to_csv(output_csv, index=False)
    print(f"[+] Successfully generated research paper dataset: {output_csv}")
    print(f"    Total rows: {len(df_paper):,}")

    # Print first 10 rows matching Table 1
    print("\n=== Table 1. Sample dataset of the proposed system (First 10 Rows) ===")
    sample_10 = df_paper.head(10).to_string(index=False)
    print(sample_10)

    md_sample_path = os.path.join(dataset_dir, "Table1_Sample_Dataset.md")
    with open(md_sample_path, "w", encoding="utf-8") as f:
        f.write("### Table 1. Sample dataset of the proposed system.\n\n")
        f.write("| S. No. | EMG sensor reading | Force sensor reading | Output voltage (DC) |\n")
        f.write("| :---: | :---: | :---: | :---: |\n")
        for _, row in df_paper.head(10).iterrows():
            f.write(f"| {int(row['S. No.'])} | {row['EMG sensor reading']:.1f} | {row['Force sensor reading']:.1f} | {row['Output voltage (DC)']:.2f} |\n")
        f.write("\n")
    print(f"\n[+] Markdown table preview saved: {md_sample_path}")

    return df_paper

if __name__ == "__main__":
    convert_to_paper_format()
