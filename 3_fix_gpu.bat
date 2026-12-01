@echo off
setlocal
cd /d "%~dp0"

REM Fix v3: PyTorch and torchcodec must be a MATCHING pair.
REM History: venv had torch 2.14.1+cpu (all CPU) -> v2 installed torch
REM 2.6.0+cu124 (GPU worked) but the already-installed torchcodec was
REM built for a newer torch, so its DLL failed with:
REM   "The procedure entry point torch_get_const_data_ptr could not be
REM    located in ... torchcodec\libtorchcodec_image.dll"
REM pyannote-audio 4.x also requires torch>=2.8. This fix installs the
REM matching torch + torchvision + torchaudio + torchcodec set from the
REM CUDA 12.8 index (pip resolves a pair built for the same torch).
REM IMPORTANT: Close the GPU Server window and the main dub window
REM first, otherwise Windows locks the torch files and install fails.

if exist "venv\Scripts\python.exe" goto venv_ok
echo [ERROR] venv not found. Run 1_install_single_pc.bat first.
pause
exit /b 1
:venv_ok

echo ==============================================================
echo   GPU FIX v3 - Install matching PyTorch + torchcodec (CUDA)
echo ==============================================================
echo.
echo [check] Current state:
"venv\Scripts\python.exe" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"venv\Scripts\python.exe" -c "import torchcodec; print('torchcodec import OK')" 2>nul
if errorlevel 1 goto do_install
"venv\Scripts\python.exe" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if not errorlevel 1 goto already_ok

:do_install
echo.
echo [fix] Installing matching torch / torchvision / torchaudio /
echo       torchcodec from the CUDA 12.8 index (a few minutes)...
"venv\Scripts\python.exe" -m pip install --force-reinstall torch torchvision torchaudio torchcodec --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto install_fail

echo.
echo [check] After install:
"venv\Scripts\python.exe" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"venv\Scripts\python.exe" -c "import torch, torchcodec; assert torch.cuda.is_available(); print('torchcodec import OK, GPU OK')"
if errorlevel 1 goto still_fail

echo.
echo ==============================================================
echo   [OK] GPU + torchcodec are now matched and working.
echo   Close this window and run 2_run_single_pc.bat again.
echo ==============================================================
pause
exit /b 0

:already_ok
echo.
echo [OK] GPU and torchcodec already work. Nothing to fix.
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
echo [ERROR] Installed, but the GPU / torchcodec check still fails.
echo Send a screenshot of this whole window to Pip.
pause
exit /b 1
