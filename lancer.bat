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
rem Blue palette set here, not in .streamlit/config.toml: that file also styles app.py, the public demo
python -m streamlit run app_enterprise.py --server.address localhost --server.port 8533 --browser.gatherUsageStats false ^
  --theme.primaryColor "#0046AD" ^
  --theme.light.primaryColor "#0046AD" --theme.light.backgroundColor "#FFFFFF" ^
  --theme.light.secondaryBackgroundColor "#EEF3FA" --theme.light.textColor "#001C45" ^
  --theme.dark.primaryColor "#ABC6EF" --theme.dark.backgroundColor "#001C45" ^
  --theme.dark.secondaryBackgroundColor "#002A68" --theme.dark.textColor "#EEF3FA" %*
if not defined LANCER_NO_PAUSE pause
