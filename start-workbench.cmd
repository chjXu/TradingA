@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv. See README.md for the Python setup.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m streamlit run quant\ui\app.py --server.address 127.0.0.1 --browser.serverAddress 127.0.0.1 --browser.gatherUsageStats false
set "result=%ERRORLEVEL%"
popd
if not "%result%"=="0" pause
exit /b %result%
