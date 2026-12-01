@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo cache\ ဖိုဒါထဲက ဖိုင်ဟောင်းအားလုံးကို ဖျက်မလား?
pause
if exist "cache" (
    rmdir /s /q "cache"
    mkdir "cache"
    echo [OK] cache\ ရှင်းပြီးပါပြီ!
)
pause
