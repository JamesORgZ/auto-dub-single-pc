@echo off
REM Helper: runs the GPU server in its own window (called by 2_run_single_pc.bat).
REM Kept quote-free so the launcher never hits nested-quote bugs.
cd /d "%~dp0"
set "VOXCPM_LAZY_LOAD=1"
call "venv\Scripts\activate.bat"
python gpu_server.py
pause
