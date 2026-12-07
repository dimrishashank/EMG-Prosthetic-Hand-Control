@echo off
title EMG & FSR Data Collection Pipeline (Auto-Append)
cd /d "%~dp0"
python collect_emg_data.py %*
pause
