@echo off
title Smart Navigation System - Prototype Mode
cd /d "%~dp0"
echo ============================================================
echo Starting Smart Navigation System (Prototype Mode)...
echo Start Location: Goraguntepalya
echo Target Destination: Nelamangala
echo ============================================================
"C:\Users\krish\.conda\envs\smart_navigation\python.exe" main.py --prototype --dest "NELAMANGALA"
pause
