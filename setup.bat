@echo off
setlocal
cd /d "%~dp0"

echo ========================================
echo       SuchnaLens - First Time Setup
echo ========================================

if not exist "venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 goto error
)

echo Installing required Python packages...
"venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto error
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error

echo Installing/checking spaCy English model...
"venv\Scripts\python.exe" -m spacy download en_core_web_sm
if errorlevel 1 goto error

echo.
echo Setup completed successfully. You can now run run.bat.
pause
exit /b 0

:error
echo.
echo SETUP FAILED. Check the error above and your internet connection.
pause
exit /b 1
