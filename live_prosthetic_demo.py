"""
================================================================================
Project : Electromyography Based Prosthetic Limb Control using AI
Module  : Lag-Free, Brownout-Safe Live Prosthetic Hand AI Controller
Hardware: Arduino Uno (Auto-Detect COM) + MyoWare sEMG (A0) + 2x SG90 Servos (Pins 9,10)
================================================================================
"""

import os
import sys
import json
import time
import pickle
import re
import subprocess
from collections import deque
import numpy as np
import serial
import serial.tools.list_ports

CAL_PATH = os.path.join("models", "hand_calibration.json")
RF_MVC_PATH = os.path.join("models", "rf_mvc_live.pkl")
RF_FULL_PATH = os.path.join("models", "rf_force_regressor.pkl")
CNN_LSTM_PATH = os.path.join("models", "cnn_bilstm_model.pt")

EMG_RE = re.compile(r"EMG:\s*(\d+)")
WIN_LEN = 15   # 150 ms smoothing window @ 100 Hz
DEFAULT_CAL = {"open1": 30, "close1": 140, "open2": 159, "close2": 30}

MODE_SPECS = {
    "1": {"label": "Mode 1: Hybrid RF LUT (72.0 ms)", "req_samples": WIN_LEN},
    "2": {"label": "Mode 2: 1D-CNN + Bi-LSTM (73.0 ms)", "req_samples": 20},
    "3": {"label": "Mode 3: Full 200-Tree RF Baseline (110.4 ms)", "req_samples": 20},
}


def find_arduino_port():
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        print("[!] No serial ports found! Check USB cable and close Arduino Serial Plotter.")
        return None
    for p in ports:
        desc = (p.description or "").lower()
        if "arduino" in desc or getattr(p, "vid", None) == 0x2341:
            print(f"[+] Auto-selected Arduino port: {p.device} ({p.description})")
            return p.device
    print(f"[+] Selected serial port: {ports[0].device} ({ports[0].description})")
    return ports[0].device


def free_serial_port():
    """Terminate Arduino IDE's background serial-monitor.exe if it is locking the COM port."""
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/F", "/IM", "serial-monitor.exe"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            time.sleep(0.3)
        except Exception:
            pass


def open_arduino(port_name):
    free_serial_port()
    ser = serial.Serial(port_name, 115200, timeout=0.05, write_timeout=2.0)
    time.sleep(2.0)
    ser.reset_input_buffer()
    ser.reset_output_buffer()
    return ser


def is_port_busy_error(exc):
    """Return True when the OS/pySerial error indicates another app holds the COM port."""
    if isinstance(exc, PermissionError):
        return True
    winerr = getattr(exc, "winerror", None)
    msg = str(exc).lower()
    return winerr == 5 or "permissionerror(13" in msg or "access is denied" in msg


def connect_arduino_with_retry(port_name):
    """Connect to the Arduino port, allowing the user to close Serial Monitor and retry."""
    while True:
        print(f"[+] Connecting to {port_name}...")
        try:
            return open_arduino(port_name)
        except (serial.SerialException, PermissionError) as exc:
            if not is_port_busy_error(exc):
                raise
            print(f"[!] Access denied on {port_name}. Close Serial Monitor or Serial Plotter in Arduino IDE.")
            input("    Press [ENTER] to retry the connection, or Ctrl+C to cancel... ")


def parse_emg(line):
    m = EMG_RE.search(line)
    if m:
        val = int(m.group(1))
        if 0 <= val <= 1023:
            return val
    return None


def load_hand_calibration():
    if os.path.exists(CAL_PATH):
        with open(CAL_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return dict(DEFAULT_CAL)


def save_hand_calibration(cal):
    os.makedirs("models", exist_ok=True)
    with open(CAL_PATH, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)
    print(f"[+] Saved calibration to {CAL_PATH}: {cal}")


def send_cmd(ser, text):
    payload = (text.strip() + "\n").encode("ascii")
    try:
        ser.write(payload)
    except serial.SerialTimeoutException:
        ser.reset_output_buffer()
        ser.write(payload)


def read_lines_nonblocking(ser, rx_buf):
    """Drain all waiting bytes from serial immediately without blocking."""
    waiting = ser.in_waiting
    if waiting > 0:
        chunk = ser.read(waiting).decode("utf-8", errors="ignore")
        rx_buf += chunk
        lines = rx_buf.split("\n")
        return lines[:-1], lines[-1]
    return [], rx_buf


def calibrate_angles_mode(ser):
    cal = load_hand_calibration()
    a1, a2 = cal["open1"], cal["open2"]
    print("\n" + "=" * 70)
    print("  SAFE SERVO ANGLE CALIBRATION (PROTECT NYLON TENDONS!)  ")
    print("=" * 70)
    print("Commands: a1 <deg>, a2 <deg>, setopen, setclose, test, done")
    print("-" * 70)

    send_cmd(ser, f"RAW:{a1},{a2}")

    while True:
        cmd = input(f"[S1={a1}, S2={a2} | Open=({cal['open1']},{cal['open2']}) Close=({cal['close1']},{cal['close2']})] > ").strip().lower()
        if cmd in ("done", "quit", "exit"):
            save_hand_calibration(cal)
            break
        elif cmd == "setopen":
            cal["open1"], cal["open2"] = a1, a2
            save_hand_calibration(cal)
        elif cmd == "setclose":
            cal["close1"], cal["close2"] = a1, a2
            save_hand_calibration(cal)
        elif cmd == "test":
            try:
                send_cmd(ser, f"CAL:{cal['open1']},{cal['close1']},{cal['open2']},{cal['close2']}")
                print("  -> Opening (G:0)...")
                send_cmd(ser, "G:0")
                time.sleep(1.5)
                print("  -> Closing (G:100)...")
                send_cmd(ser, "G:100")
                time.sleep(1.5)
                print("  -> Opening back (G:0)...")
                send_cmd(ser, "G:0")
                time.sleep(1.2)
            except Exception as e:
                print(f"  [!] Serial error during test: {e}")
        elif cmd.startswith("a1 "):
            try:
                a1 = max(10, min(175, int(cmd.split()[1])))
            except ValueError:
                print("  [!] Use e.g.: a1 140")
                continue
            try:
                ser.reset_input_buffer()
                send_cmd(ser, f"RAW:{a1},{a2}")
            except Exception as e:
                print(f"  [!] Serial error: {e}")
        elif cmd.startswith("a2 "):
            try:
                a2 = max(10, min(175, int(cmd.split()[1])))
            except ValueError:
                print("  [!] Use e.g.: a2 30")
                continue
            try:
                ser.reset_input_buffer()
                send_cmd(ser, f"RAW:{a1},{a2}")
            except Exception as e:
                print(f"  [!] Serial error: {e}")
        else:
            print("  [!] Unknown command. Try: a1 140, a2 30, setopen, setclose, test, done")


def run_user_tare_calibration(ser):
    while True:
        print("\n--- STEP 1: 2.5-SECOND REST CALIBRATION ---")
        input(">>> Keep forearm completely RELAXED (charger unplugged!), then press [ENTER]... <<<")
        ser.reset_input_buffer()
        rx_buf = ""
        rest_adcs = []
        t0 = time.time()
        while time.time() - t0 < 2.5:
            lines, rx_buf = read_lines_nonblocking(ser, rx_buf)
            for ln in lines:
                v = parse_emg(ln.strip())
                if v is not None:
                    rest_adcs.append(v)
            time.sleep(0.01)

        if not rest_adcs:
            print("[!] No EMG data received! Check USB/Arduino.")
            continue

        rest_v = (np.array(rest_adcs) * 5.0) / 1023.0
        v_rest = float(np.median(rest_v))
        rest_std = float(np.std(rest_v))
        mean_adc = float(np.median(rest_adcs))
        v_thresh = v_rest + max(0.035, 2.5 * rest_std)

        print(f"[OK] Resting Baseline = {mean_adc:.0f} ADC ({v_rest:.3f} V, std={rest_std:.3f} V) | Noise Cutoff = {v_thresh:.3f} V")
        if v_rest > 0.80 or rest_std > 0.12:
            print("[!] WARNING: Rest EMG is very high/noisy! Check:")
            print("    1) Unplug laptop charger (50 Hz noise)")
            print("    2) Check all 3 sticky pads & MyoWare A0/5V/GND wires")
            retry = input("    Press [r] to retry Rest calibration, or [ENTER] to continue anyway: ").strip().lower()
            if retry == "r":
                continue
        break

    print("\n--- STEP 2: 2.5-SECOND COMFORTABLE FIRM FLEX ---")
    input(">>> Make a comfortable FIRM FIST (100% grip effort) and press [ENTER]... <<<")
    ser.reset_input_buffer()
    rx_buf = ""
    mvc_adcs = []
    t0 = time.time()
    while time.time() - t0 < 2.5:
        lines, rx_buf = read_lines_nonblocking(ser, rx_buf)
        for ln in lines:
            v = parse_emg(ln.strip())
            if v is not None:
                mvc_adcs.append(v)
        time.sleep(0.01)

    mvc_v = (np.array(mvc_adcs) * 5.0) / 1023.0 if mvc_adcs else np.array([v_thresh + 0.35])
    v_mvc = float(np.percentile(mvc_v, 75))
    if v_mvc <= v_thresh + 0.06:
        print("[!] Warning: Flex signal barely exceeded Rest! Using safe default span (+0.30 V).")
        v_mvc = v_thresh + 0.30
    print(f"[OK] Target Flex = {float(np.percentile(mvc_adcs, 75)) if mvc_adcs else 0:.0f} ADC ({v_mvc:.3f} V) | Active Span = {v_mvc - v_thresh:.3f} V")
    return v_rest, v_thresh, v_mvc


def build_rf_lookup_table():
    """Precompute exact Hybrid (Research Paper %MVC + Random Forest) curve for <1 us inference."""
    if not os.path.exists(RF_MVC_PATH):
        raise FileNotFoundError(f"Missing {RF_MVC_PATH}. Run train_models.py first.")
    with open(RF_MVC_PATH, "rb") as f:
        rf_mvc = pickle.load(f)
    grid = np.linspace(0.0, 1.0, 1001).reshape(-1, 1)
    v_rf_grid = rf_mvc.predict(grid)
    v_formula_grid = (grid.ravel() ** 0.75) * 3.05
    hybrid_grid = np.clip(0.7 * v_formula_grid + 0.3 * v_rf_grid, 0.0, 3.1)
    hybrid_grid[0] = 0.0
    return hybrid_grid


def load_cnn_bilstm():
    if not os.path.exists(CNN_LSTM_PATH):
        raise FileNotFoundError(f"Missing {CNN_LSTM_PATH}. Run train_models.py first.")
    import torch
    from train_models import DualHeadCNNBiLSTM
    model = DualHeadCNNBiLSTM(in_channels=2, num_classes=3)
    try:
        state = torch.load(CNN_LSTM_PATH, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(CNN_LSTM_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, torch


def load_full_rf():
    """Load full 200-tree 11-feature Random Forest regressor baseline (Mode 3)."""
    if not os.path.exists(RF_FULL_PATH):
        raise FileNotFoundError(f"Missing {RF_FULL_PATH}. Run train_models.py first.")
    from train_models import extract_features
    with open(RF_FULL_PATH, "rb") as f:
        rf_full = pickle.load(f)
    return rf_full, extract_features


def predict_force_voltage(mode_id, emg_buf, v_rest, v_thresh, v_mvc, mvc_pct,
                          rf_lut=None, dl_model=None, torch_mod=None, rf_full=None, extract_fn=None):
    """Run one inference step for Mode 1 (LUT), Mode 2 (CNN+Bi-LSTM), or Mode 3 (Full 200-Tree RF)."""
    if mode_id == "2":
        w20 = np.array(emg_buf, dtype=np.float32)
        v_t = np.clip(w20 - v_rest, 0.0, 2.0)
        v_m = np.clip((w20 - v_thresh) / max(0.05, v_mvc - v_thresh), 0.0, 1.2)
        seq = torch_mod.from_numpy(np.stack([v_t, v_m], axis=-1)).unsqueeze(0)
        with torch_mod.no_grad():
            _, pv = dl_model(seq)
        dl_v = float(np.clip(pv.item(), 0.0, 3.0))
        return float(np.clip(0.5 * (mvc_pct ** 0.75 * 3.05) + 0.5 * (dl_v * 1.8), 0.0, 3.1))
    if mode_id == "3":
        w20 = np.array(emg_buf, dtype=float)
        v_t = w20 - v_rest
        v_m = v_t / max(1e-4, v_mvc - v_rest)
        feats = np.asarray(extract_fn(w20, v_t, v_m), dtype=np.float32).reshape(1, -1)
        return float(np.clip(rf_full.predict(feats)[0], 0.0, 3.1))
    idx = int(round(mvc_pct * 1000))
    return float(rf_lut[idx])


def run_live_ai_mode(port_name, mode_override=None, use_dl_override=None):
    if mode_override is not None and str(mode_override) in MODE_SPECS:
        mode_id = str(mode_override)
    elif use_dl_override is not None:
        mode_id = "2" if bool(use_dl_override) else "1"
    else:
        print("\nChoose AI Inference Mode:")
        print("  [1] Mode 1: Hybrid RF LUT (70/30 blend, <0.001 ms compute -> 72.0 ms total, <100 ms)")
        print("  [2] Mode 2: Dual-Head 1D-CNN + Bi-LSTM (50/50 blend, 0.95 ms CPU -> 73.0 ms total, <100 ms)")
        print("  [3] Mode 3: Full 200-Tree RF Baseline (38.34 ms traversal -> 110.4 ms total >100 ms)")
        m_choice = input("Select 1, 2, or 3 [Default: 1]: ").strip()
        mode_id = m_choice if m_choice in MODE_SPECS else "1"

    mode_label = MODE_SPECS[mode_id]["label"]
    print(f"[+] Selected Mode: {mode_label}")

    # Load AI model BEFORE opening serial so buffer never overflows during model import!
    rf_lut = dl_model = torch_mod = rf_full = extract_fn = None
    if mode_id == "2":
        print("[+] Loading Mode 2 (1D-CNN + Bi-LSTM PyTorch model, please wait ~5s)...")
        dl_model, torch_mod = load_cnn_bilstm()
    elif mode_id == "3":
        print("[+] Loading Mode 3 (Full 200-Tree 11-Feature Random Forest Baseline)...")
        rf_full, extract_fn = load_full_rf()
    else:
        print("[+] Loading Mode 1 (Hybrid Random Forest + %MVC Formula LUT)...")
        rf_lut = build_rf_lookup_table()

    ser = connect_arduino_with_retry(port_name)

    try:
        cal = load_hand_calibration()
        cal_cmd = f"CAL:{cal['open1']},{cal['close1']},{cal['open2']},{cal['close2']}"
        send_cmd(ser, cal_cmd)
        send_cmd(ser, "G:0")

        v_rest, v_thresh, v_mvc = run_user_tare_calibration(ser)

        use_plot = input("\nShow live matplotlib waveform dashboard? (y/n) [Default: y]: ").strip().lower() != "n"
        fig = ax1 = ax2 = line_emg = line_pred = title_txt = plt_mod = None
        hist_emg = deque([v_rest] * 150, maxlen=150)
        hist_pred = deque([0.0] * 150, maxlen=150)

        if use_plot:
            import matplotlib.pyplot as plt
            plt_mod = plt
            plt.ion()
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
            line_emg, = ax1.plot(list(hist_emg), color="#2563eb", lw=1.8, label="Forearm sEMG Voltage (V)")
            ax1.axhline(v_thresh, color="#16a34a", ls="--", lw=1.2, label=f"Rest Cutoff ({v_thresh:.2f}V)")
            ax1.axhline(v_mvc, color="#dc2626", ls="--", lw=1.2, label=f"100% Grip ({v_mvc:.2f}V)")
            ax1.set_ylim(max(0.0, v_rest - 0.15), max(0.8, v_mvc * 1.3))
            ax1.set_ylabel("sEMG (V)")
            ax1.grid(True, ls="--", alpha=0.4)
            ax1.legend(loc="upper right", fontsize=8.5)
            title_txt = ax1.set_title(f"Live AI Control ({mode_label}) | Running...")

            line_pred, = ax2.plot(list(hist_pred), color="#16a34a", lw=2.0, label="Predicted Force Voltage (V)")
            ax2.set_ylim(-0.1, 3.3)
            ax2.set_ylabel("Predicted Force (V)")
            ax2.set_xlabel("Recent Samples (100 Hz)")
            ax2.grid(True, ls="--", alpha=0.4)
            ax2.legend(loc="upper right", fontsize=8.5)
            plt.tight_layout()
            plt.show(block=False)

        print("\n" + "=" * 75)
        print(f"  LIVE AI PROSTHETIC CONTROL ACTIVE [{mode_label}] (Ctrl+C to stop)")
        print("=" * 75)

        emg_buf = deque(maxlen=20)
        required_samples = MODE_SPECS[mode_id]["req_samples"]
        rx_buf = ""
        smooth_grip = 0.0
        last_sent_pct = -1
        last_pred_t = time.time()
        last_ui_t = time.time()
        last_cal_sync_t = time.time()
        last_data_t = time.time()
        pred_volt = 0.0
        mvc_pct = 0.0
        zone_label = "Rest"

        ser.reset_input_buffer()

        while True:
            try:
                lines, rx_buf = read_lines_nonblocking(ser, rx_buf)
            except Exception as e:
                print(f"\n[!] USB disconnected ({e}). Auto-reconnecting {port_name}...")
                try:
                    ser.close()
                except Exception:
                    pass
                time.sleep(1.5)
                try:
                    ser = open_arduino(port_name)
                    send_cmd(ser, cal_cmd)
                    emg_buf.clear()
                    rx_buf = ""
                    last_sent_pct = -1
                    last_data_t = time.time()
                    print("[+] Reconnected! Resuming live AI control...")
                except Exception:
                    continue

            if lines:
                last_data_t = time.time()
                for ln in lines:
                    s_ln = ln.strip()
                    if s_ln == "BOOT:READY":
                        send_cmd(ser, cal_cmd)
                        continue
                    adc = parse_emg(s_ln)
                    if adc is not None:
                        v_emg = (adc * 5.0) / 1023.0
                        emg_buf.append(v_emg)
                        hist_emg.append(v_emg)
            elif (time.time() - last_data_t) > 2.0:
                print("\n[!] No EMG stream for 2s -> resetting serial connection...")
                try:
                    ser.close()
                except Exception:
                    pass
                time.sleep(1.0)
                try:
                    ser = open_arduino(port_name)
                    send_cmd(ser, cal_cmd)
                    emg_buf.clear()
                    rx_buf = ""
                    last_sent_pct = -1
                    last_data_t = time.time()
                except Exception:
                    pass

            now = time.time()

            if (now - last_cal_sync_t) >= 3.0:
                last_cal_sync_t = now
                try:
                    send_cmd(ser, cal_cmd)
                except Exception:
                    pass

            if len(emg_buf) >= required_samples and (now - last_pred_t) >= 0.05:
                last_pred_t = now
                w = np.array(list(emg_buf)[-WIN_LEN:], dtype=float)
                # Use median over 150ms window so single servo electrical spikes are ignored
                v_med = float(np.median(w))
                mvc_pct = float(np.clip((v_med - v_thresh) / max(0.05, v_mvc - v_thresh), 0.0, 1.0))

                if mvc_pct <= 0.04:
                    pred_volt = 0.0
                    zone_label = "Rest"
                    target_pct = 0.0
                else:
                    pred_volt = predict_force_voltage(
                        mode_id, emg_buf, v_rest, v_thresh, v_mvc, mvc_pct,
                        rf_lut=rf_lut, dl_model=dl_model, torch_mod=torch_mod,
                        rf_full=rf_full, extract_fn=extract_fn,
                    )

                    zone_label = "Light/Med Grip" if mvc_pct < 0.60 else "Power Grip"
                    target_pct = float(np.clip((pred_volt / 2.65) * 100.0, 8.0, 100.0))

                smooth_grip = 0.55 * smooth_grip + 0.45 * target_pct
                send_pct = int(round(smooth_grip))
                if abs(send_pct - last_sent_pct) >= 2:
                    try:
                        send_cmd(ser, f"G:{send_pct}")
                        last_sent_pct = send_pct
                    except Exception:
                        pass

                hist_pred.append(pred_volt)
                bar = "#" * (send_pct // 5)
                print(f"  EMG: {hist_emg[-1]:.2f}V | MVC: {mvc_pct*100:4.0f}% | Force: {pred_volt:.2f}V | {zone_label:<14s} | Grip: {send_pct:3d}% [{bar:<20s}]", end="\r", flush=True)

            if use_plot and (now - last_ui_t) >= 0.12:
                last_ui_t = now
                try:
                    if not plt_mod.fignum_exists(fig.number):
                        use_plot = False
                    else:
                        line_emg.set_ydata(list(hist_emg))
                        line_pred.set_ydata(list(hist_pred))
                        title_txt.set_text(f"Live AI Control ({mode_label}) | {zone_label} | MVC: {mvc_pct*100:.0f}% | Force: {pred_volt:.2f}V | Grip: {int(round(smooth_grip))}%")
                        fig.canvas.draw_idle()
                        fig.canvas.flush_events()
                except Exception:
                    use_plot = False

            time.sleep(0.005)

    except KeyboardInterrupt:
        print("\n[!] Stopping safely -> opening prosthetic hand...")
        try:
            send_cmd(ser, "G:0")
            time.sleep(0.4)
        except Exception:
            pass
    finally:
        try:
            ser.close()
        except Exception:
            pass


def main():
    port = find_arduino_port()
    if not port:
        return

    print("\nSelect Mode:")
    print("  [1] Calibrate Hand Servo Angles (Open & Close limits)")
    print("  [2] Run Live AI Prosthetic Hand Controller")
    choice = input("Enter 1 or 2 [Default: 2]: ").strip()
    if choice == "1":
        try:
            ser = connect_arduino_with_retry(port)
        except Exception as e:
            print(f"[!] Could not open {port}: {e}")
            return
        try:
            calibrate_angles_mode(ser)
        finally:
            ser.close()
    else:
        run_live_ai_mode(port)


if __name__ == "__main__":
    main()
