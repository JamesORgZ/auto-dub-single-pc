@echo off
setlocal
cd /d "%~dp0"

echo ==============================================================
echo   AI Drama Auto-Dubbing - SINGLE PC INSTALLER - RTX 3060
echo ==============================================================
echo.

REM 1. Find Python 3.10 / 3.11 / 3.12
set "PY_CMD="
py -3.11 --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.11"
if defined PY_CMD goto py_found
py -3.10 --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.10"
if defined PY_CMD goto py_found
py -3.12 --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=py -3.12"
if defined PY_CMD goto py_found
python --version >nul 2>&1
if not errorlevel 1 set "PY_CMD=python"
if defined PY_CMD goto py_found

echo [ERROR] Python not found. Please install Python 3.11 first and tick Add to PATH.
echo Download: https://www.python.org/downloads/release/python-3119/
pause
exit /b 1

:py_found
echo [1/6] Using Python: %PY_CMD%
%PY_CMD% --version
echo.

REM Check requirements file exists before doing heavy installs
if exist "requirements_single_pc.txt" goto req_ok
echo [ERROR] requirements_single_pc.txt not found in this folder.
echo [ERROR] This installer cannot continue without it.
echo [ERROR] Please check the folder contents and send a screenshot.
pause
exit /b 1
:req_ok

REM 2. Create venv
if exist "venv\Scripts\python.exe" goto venv_exists
echo [2/6] Creating virtual environment venv...
%PY_CMD% -m venv venv
if errorlevel 1 goto venv_fail
goto venv_done
:venv_exists
echo [2/6] Existing venv found - reusing.
goto venv_done
:venv_fail
echo [ERROR] Failed to create venv.
pause
exit /b 1
:venv_done

call "venv\Scripts\activate.bat"
python -m pip install --upgrade pip setuptools wheel

REM 3. Install PyTorch CUDA
echo.
echo [3/6] Installing PyTorch CUDA 12.4 for RTX 3060 GPU...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
if not errorlevel 1 goto torch_done
echo [WARN] CUDA 12.4 wheel failed - retrying CUDA 12.1...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
:torch_done

REM 4. Install all Single-PC dependencies
echo.
echo [4/6] Installing AI Dubbing and Server packages...
pip install -r requirements_single_pc.txt
if not errorlevel 1 goto req_done
echo.
echo [WARN] Some packages failed - please check the log above.
:req_done

REM 5. Playwright browser fallback
echo.
echo [5/6] Ensuring Playwright browser support...
python -m playwright install chromium

REM 6. Check FFmpeg and create working folders
echo.
echo [6/6] Checking FFmpeg and creating project folders...
where ffmpeg >nul 2>&1
if not errorlevel 1 goto ffmpeg_ok
echo [INFO] FFmpeg not found - trying auto install with winget...
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
if not errorlevel 1 goto ffmpeg_ok
echo [WARN] FFmpeg auto install failed. Download from https://www.gyan.dev/ffmpeg/builds/
echo [WARN] Put ffmpeg.exe and ffprobe.exe into this folder.
goto folders
:ffmpeg_ok
echo [OK] FFmpeg found.
:folders

if not exist "input_videos" mkdir "input_videos"
if not exist "output" mkdir "output"
if not exist "cache" mkdir "cache"
if not exist "voice_refs" mkdir "voice_refs"
if not exist "burmese_lora" mkdir "burmese_lora"

echo.
echo ==============================================================
echo   INSTALL COMPLETE - Single PC Ready
echo ==============================================================
echo.
echo Next steps:
echo   1. Copy burmese_lora and voice_refs from your old PC folder into this folder.
echo   2. Put videos to translate into input_videos folder.
echo   3. Run 2_run_single_pc.bat
echo.
pause
