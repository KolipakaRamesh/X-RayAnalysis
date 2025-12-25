@echo off
REM Quick Start Script for X-Ray Vision AI

echo ============================================================
echo X-Ray Vision AI - Quick Start
echo ============================================================
echo.

REM Check if virtual environment exists
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
    echo.
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate
echo.

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt
echo.

REM Run tests
echo Running tests...
python tests\test_system.py
echo.

REM Start the server
echo ============================================================
echo Starting Flask server...
echo ============================================================
echo.
echo The web interface will be available at:
echo http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo.

python app.py

pause
