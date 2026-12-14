@echo off
cd /d "%~dp0"
echo Starting HPMO Web Dashboard in your browser...
python -m streamlit run app_web.py
pause
