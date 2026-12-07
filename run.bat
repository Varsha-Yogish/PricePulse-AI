@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Please run setup.bat first.
  pause
  exit /b 1
)
call .venv\Scripts\activate
if not exist models\pricepulse_xgb.joblib (
  echo Model files missing. Run setup.bat first.
  pause
  exit /b 1
)
echo Starting PricePulse API on http://127.0.0.1:8000
start "PricePulse API" /D "%~dp0" cmd /k "call .venv\Scripts\activate && python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
timeout /t 4 /nobreak >nul
echo Starting PricePulse dashboard on http://localhost:8501
streamlit run frontend\app.py
pause
