@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found. Please run setup.bat first.
    pause
    exit /b 1
)

echo Checking SuchnaLens dependencies...
"venv\Scripts\python.exe" -c "import streamlit, spacy; spacy.load('en_core_web_sm')" >nul 2>&1
if errorlevel 1 (
    echo spaCy English model or a required package is missing.
    echo Installing/checking the spaCy English model now...
    "venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto error
    "venv\Scripts\python.exe" -m spacy download en_core_web_sm
    if errorlevel 1 goto error
)

echo Starting SuchnaLens in your browser...
"venv\Scripts\python.exe" -m streamlit run app.py
exit /b 0

:error
echo.
echo Could not prepare SuchnaLens. Check your internet connection and errors above.
pause
exit /b 1
