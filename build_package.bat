@echo off
setlocal
title Build Handwritten Animation Studio Package
cd /d "%~dp0"

echo =========================================================
echo   Building Handwritten Animation Studio Package...
echo =========================================================

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Virtual environment .venv not found.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m pip show pyinstaller >nul 2>&1
if errorlevel 1 (
    echo Installing PyInstaller...
    ".venv\Scripts\python.exe" -m pip install pyinstaller
)

echo [1/3] Running PyInstaller...
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean HandwrittenAnimationStudio.spec
if errorlevel 1 (
    echo ERROR: PyInstaller build failed.
    pause
    exit /b 1
)

echo [2/3] Creating Portable ZIP...
".venv\Scripts\python.exe" -c "import shutil; shutil.make_archive('dist/HandwrittenAnimationStudio-Windows-Portable', 'zip', 'dist/HandwrittenAnimationStudio')"

echo [3/3] Checking for Inno Setup 6...
set "ISCC="
if exist "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" set "ISCC=C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if exist "C:\Program Files\Inno Setup 6\ISCC.exe" set "ISCC=C:\Program Files\Inno Setup 6\ISCC.exe"

if defined ISCC (
    echo Building Windows Installer via Inno Setup...
    "%ISCC%" installer.iss
) else (
    echo Note: Inno Setup 6 not installed locally.
    echo Portable ZIP is ready in dist\HandwrittenAnimationStudio-Windows-Portable.zip
    echo Push a tag v2.1.0 to GitHub to auto-build the Setup.exe via GitHub Actions!
)

echo.
echo =========================================================
echo   Build Complete! Output files are in: %CD%\dist
echo =========================================================
pause
