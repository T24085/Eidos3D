@echo off
setlocal

cd /d "%~dp0"

if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_CMD=%~dp0.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "PYTHON_CMD=python"
    ) else (
        where py >nul 2>nul
        if %errorlevel%==0 (
            set "PYTHON_CMD=py -3"
        )
    )
)

if not defined PYTHON_CMD (
    echo Python was not found.
    echo Install Python or create a local .venv, then run this launcher again.
    pause
    exit /b 1
)

%PYTHON_CMD% -c "import streamlit" >nul 2>nul
if %errorlevel% neq 0 (
    echo Streamlit is not installed for %PYTHON_CMD%.
    echo Run: %PYTHON_CMD% -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo Starting MachineLearningDesign UI...
echo Open http://localhost:8501 if the browser does not open automatically.
%PYTHON_CMD% -m streamlit run "%~dp0streamlit_app.py"
