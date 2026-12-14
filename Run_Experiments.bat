@echo off
cd /d "%~dp0"
echo Running full HPMO ML training and HPC simulation...
python run_all.py
echo.
echo Press any key to close...
pause >nul
