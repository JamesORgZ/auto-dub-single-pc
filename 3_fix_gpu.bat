@echo off
setlocal
cd /d "%~dp0"

REM Fix v4: PyTorch and torchcodec must be a MATCHING pair.
REM History: venv had torch 2.14.1+cpu (all CPU) -> v2 installed torch
REM 2.6.0+cu124 (GPU worked) but the already-installed torchcodec was
REM built for a newer torch, so its DLL failed with:
REM   "The procedure entry point torch_get_const_data_ptr could not be
REM    located in ... torchcodec\libtorchcodec_image.dll"
REM v3 failed because torchcodec is not published on the cu128 index.
REM v4 pins the verified matching set (torchcodec compatibility table):
REM   torch 2.11.0+cu128 + torchvision 0.26.0 + torchaudio 2.11.0
REM   from the CUDA 12.8 index, plus torchcodec 0.11.0 from PyPI
REM   (0.11 is the exact pair for torch 2.11; pyannote-audio 4.x also
REM   requires torch>=2.8, which 2.11 satisfies).
REM IMPORTANT: Close the GPU Server window and the main dub window
REM first, otherwise Windows locks the torch files and install fails.
REM If a Windows "Entry Point Not Found" popup appears during a check,
REM just click OK - the bat is testing the broken DLL on purpose.

if exist "venv\Scripts\python.exe" goto venv_ok
echo [ERROR] venv not found. Run 1_install_single_pc.bat first.
pause
exit /b 1
:venv_ok

echo ==============================================================
echo   GPU FIX v4 - Matching PyTorch 2.11 + torchcodec 0.11
echo ==============================================================
echo.
echo [check] Current state:
"venv\Scripts\python.exe" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"venv\Scripts\python.exe" -c "import torch, torchcodec; assert torch.cuda.is_available(); print('torchcodec import OK')" 2>nul
if not errorlevel 1 goto already_ok

echo.
echo [fix 1/2] Installing torch 2.11.0 / torchvision 0.26.0 /
echo           torchaudio 2.11.0 from the CUDA 12.8 index...
"venv\Scripts\python.exe" -m pip install --force-reinstall torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto install_fail

echo.
echo [fix 2/2] Installing torchcodec 0.11.0 from PyPI...
"venv\Scripts\python.exe" -m pip install --force-reinstall --no-deps torchcodec==0.11.0
if errorlevel 1 goto install_fail

echo.
echo [check] After install:
"venv\Scripts\python.exe" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"venv\Scripts\python.exe" -c "import torch, torchaudio, torchcodec; assert torch.cuda.is_available(); print('torchcodec import OK, GPU OK')"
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
