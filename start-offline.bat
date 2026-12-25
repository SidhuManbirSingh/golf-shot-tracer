@echo off
setlocal
cd /d "%~dp0"

if not exist "backend\.venv\Scripts\python.exe" (
  echo [ERROR] Python virtual environment not found at backend\.venv
  echo Run: python -m venv backend\.venv ^&^& backend\.venv\Scripts\pip.exe install -r backend\requirements.txt
  pause
  exit /b 1
)

echo Starting Golf Shot Tracer (100%% Offline Local GPU Engine)...
start "Golf Shot Tracer Backend" /min cmd /c "cd /d %~dp0backend && .venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000"

timeout /t 2 /nobreak >nul
start "" "http://127.0.0.1:8000"
echo Running at http://127.0.0.1:8000
