@echo off
setlocal
cd /d "%~dp0"

REM This file is PROTECTED from auto-update (it is the running launcher).
REM All other code files are updated by update.py at startup.

if exist "venv\Scripts\python.exe" goto venv_ok
echo [ERROR] venv not found. Run 1_install_single_pc.bat first.
pause
exit /b 1
:venv_ok

echo ==============================================================
echo   AI Drama Auto-Dubbing - SINGLE PC ONE-CLICK LAUNCHER
echo ==============================================================
echo.

REM --- Auto-update: code only, settings/voices/LoRA/videos untouched ---
echo [update] Checking for updates...
"venv\Scripts\python.exe" update.py
echo.

set "VOXCPM_LAZY_LOAD=1"

REM --- Is the GPU server already running? ---
"venv\Scripts\python.exe" -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2); sys.exit(0)" >nul 2>&1
if errorlevel 1 goto start_server
echo [OK] Local GPU Server is already running on http://127.0.0.1:8000
goto run_dub

:start_server
echo [1/2] Starting Local RTX 3060 GPU Server (new window)...
start "RTX 3060 AI Dubbing GPU Server" cmd /k start_gpu_server.bat

echo [2/2] Waiting for GPU Server (http://127.0.0.1:8000/health)...
set /a WAIT_COUNT=0
:wait_loop
timeout /t 2 /nobreak >nul
set /a WAIT_COUNT+=2
"venv\Scripts\python.exe" -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2); sys.exit(0)" >nul 2>&1
if not errorlevel 1 goto server_ready
if %WAIT_COUNT% GEQ 120 goto server_timeout
echo   ... waiting (%WAIT_COUNT%s)
goto wait_loop

:server_ready
echo [OK] GPU Server Ready!
goto run_dub

:server_timeout
echo [ERROR] GPU Server did not start within 120s. Check the GPU Server window for errors.
pause
exit /b 1

:run_dub
echo.
echo ==============================================================
echo   Running dub_all.py (Single PC Mode - 127.0.0.1:8000)
echo ==============================================================
call "venv\Scripts\activate.bat"
python dub_all.py

echo.
echo ==============================================================
echo   All finished! You can keep the GPU Server window open for next time.
echo ==============================================================
pause
