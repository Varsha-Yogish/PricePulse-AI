@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  python -m venv .venv
  if errorlevel 1 (
    echo Could not create virtual environment.
    pause
    exit /b 1
  )
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if not exist dataset\pricepulse_demo.csv (
  python src\generate_data.py
)
python src\train_model.py
echo.
echo Phase 3 setup completed. Run run.bat.
pause
