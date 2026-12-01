@echo off
title VPS Tunnel - AUTO-RECONNECT - keep this window OPEN while dubbing
:loop
echo.
echo [%date% %time%] Connecting VPS tunnel: 127.0.0.1:18000 -- VPS 127.0.0.1:8000
echo (If asked, type the VPS root password. Keep this window OPEN.)
ssh -N -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ExitOnForwardFailure=yes -L 18000:127.0.0.1:8000 root@66.179.242.94
echo.
echo [%date% %time%] Tunnel closed or dropped. Reconnecting in 5 seconds...
echo (Press Ctrl+C to stop.)
timeout /t 5 /nobreak >nul
goto loop
