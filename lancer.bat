@echo off
rem XVA desk: starts the app on this computer only (localhost), so no data leaves it. Double-click to start, close this window to stop.
cd /d "%~dp0"
python -c "import streamlit, scipy, openpyxl" 2>nul || (
  echo First start: installing the Python packages, once.
  python -m pip install -r requirements.txt || (
    echo Python 3.10 or later is needed: https://www.python.org/downloads/
    pause
    exit /b 1
  )
)
python -m streamlit run app_enterprise.py --server.address localhost --server.port 8533 --browser.gatherUsageStats false %*
if not defined LANCER_NO_PAUSE pause
