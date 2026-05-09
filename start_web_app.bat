@echo off
title Spam Detection Web Application
echo ============================================================
echo    SPAM DETECTION WEB APPLICATION
echo ============================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Install requirements if needed
echo [INFO] Checking requirements...
pip install flask flask-cors -q

REM Start the application
echo.
echo [INFO] Starting web application...
echo.
python run_web_app.py

pause