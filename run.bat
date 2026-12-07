@echo off
setlocal
title Handwritten Animation Studio
echo =========================================================
echo   Starting Handwritten Animation Studio...
echo =========================================================
cd /d "%~dp0"

if not exist "app.py" (
    echo ERROR: app.py was not found in:
    echo %CD%
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: The project virtual environment was not found.
    echo Create it and install requirements with:
    echo   py -3 -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
echo   Open http://127.0.0.1:8500 in Chrome or Edge.
echo   Press Ctrl+C in this window to stop the studio.
echo.
"%CD%\.venv\Scripts\python.exe" "%CD%\app.py"
set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo Studio stopped with exit code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
