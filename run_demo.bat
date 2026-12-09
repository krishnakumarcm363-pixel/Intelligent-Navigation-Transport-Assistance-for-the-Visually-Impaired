@echo off
title Smart Navigation System - College Demo Mode
cd /d "%~dp0"
echo ============================================================
echo Starting Smart Navigation System (College Demo Mode)...
echo Controls:
echo   - Press W or Space to simulate Bus Stop Arrival
echo   - Press D to Speak / Choose Destination
echo   - Press N for Next Stop
echo   - Press E for Environment Query
echo ============================================================
"C:\Users\krish\.conda\envs\smart_navigation\python.exe" main.py --demo
pause
