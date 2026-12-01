@echo off
setlocal
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" goto venv_ok
echo [ERROR] venv not found. Run 1_install_single_pc.bat first.
pause
exit /b 1
:venv_ok

"venv\Scripts\python.exe" update.py
call "venv\Scripts\activate.bat"
python dub_all.py
pause
