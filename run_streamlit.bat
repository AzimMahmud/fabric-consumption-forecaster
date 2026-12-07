@echo off
rem Starts the Streamlit version of the Fabric Consumption Forecaster, using uv.
rem Install uv first: https://docs.astral.sh/uv/getting-started/installation/
rem The first run sets up a private Python 3.12 environment in .venv.
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
    echo uv was not found. Install it first: https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo Setting up for the first time. This downloads the packages and may take a few minutes.
    uv venv --python 3.12 .venv
    if errorlevel 1 ( pause & exit /b 1 )
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    if errorlevel 1 (
        rmdir /s /q .venv
        echo Installing the packages failed. The messages above say why. Run again.
        pause
        exit /b 1
    )
)
echo Starting. When it says the app is ready, open http://127.0.0.1:8501 in your browser.
".venv\Scripts\python.exe" -m streamlit run streamlit_app.py --server.address 127.0.0.1 %*
pause
