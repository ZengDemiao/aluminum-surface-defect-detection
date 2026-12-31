@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment...
    py -m venv .venv
    if errorlevel 1 (
        echo Failed to create the virtual environment.
        echo Please install Python 3.10 or newer and try again.
        pause
        exit /b 1
    )
)

echo [2/3] Checking dependencies...
".venv\Scripts\python.exe" -c "import streamlit, torch, torchvision, requests, dotenv" 2>nul
if errorlevel 1 (
    echo Installing dependencies. This may take several minutes...
    ".venv\Scripts\python.exe" -m pip install -r requirements_app.txt
    if errorlevel 1 (
        echo Dependency installation failed. Please check your network.
        pause
        exit /b 1
    )
)

echo [3/3] Starting the app. Keep this window open.
if not exist ".env" copy /y ".env.example" ".env" >nul
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.showEmailPrompt false --browser.gatherUsageStats false
if errorlevel 1 (
    echo The app stopped with an error. Please check the message above.
    pause
)
endlocal
