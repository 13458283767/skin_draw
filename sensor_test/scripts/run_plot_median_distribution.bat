@echo off
rem Double-click launcher: always use the project virtualenv, keep errors visible.
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" "sensor_test\scripts\plot_median_distribution.py" %*
if errorlevel 1 pause
