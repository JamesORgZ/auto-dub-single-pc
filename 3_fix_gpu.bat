@echo off
setlocal
cd /d "%~dp0"

REM Fix: venv has CPU-only PyTorch (2.14.1+cpu) so ASR/TTS all run on CPU.
REM This reinstalls the CUDA 12.4 build of PyTorch into venv.
REM IMPORTANT: Close the GPU Server window and the main dub window first,
REM otherwise Windows locks the torch files and the reinstall will fail.

if exist "venv\Scripts\python.exe" goto venv_ok
echo [ERROR] venv not found. Run 1_install_single_pc.bat first.
pause
exit /b 1
:venv_ok

echo ==============================================================
echo   GPU FIX - Reinstall PyTorch CUDA 12.4 into venv
echo ==============================================================
echo.
echo [check] Current PyTorch:
"venv\Scripts\python.exe" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

"venv\Scripts\python.exe" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if not errorlevel 1 goto already_ok

echo.
echo [fix] Installing PyTorch CUDA 12.4 (about 2.5 GB, a few minutes)...
"venv\Scripts\python.exe" -m pip install --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 goto install_fail

echo.
echo [check] After install:
"venv\Scripts\python.exe" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
"venv\Scripts\python.exe" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 goto still_fail

echo.
echo ==============================================================
echo   [OK] GPU is now visible to PyTorch.
echo   Close this window and run 2_run_single_pc.bat again.
echo   The GPU Server should print your RTX 3060 Ti, not CPU.
echo ==============================================================
pause
exit /b 0

:already_ok
echo.
echo [OK] PyTorch already sees the GPU. Nothing to fix.
pause
exit /b 0

:install_fail
echo.
echo [ERROR] pip install failed. Check your internet, make sure the GPU
echo Server and dub windows are CLOSED, then run this file again.
pause
exit /b 1

:still_fail
echo.
echo [ERROR] PyTorch is installed but CUDA is still not available.
echo Send a screenshot of this window to Pip.
pause
exit /b 1
