@echo off
title VPS Tunnel for Auto-Dub CPU Server - keep this window OPEN
echo ============================================================
echo  Auto-Dub VPS Tunnel
echo  This PC 127.0.0.1:18000  == SSH ==  VPS 127.0.0.1:8000
echo.
echo  1) Type the VPS root password when asked (typing hidden).
echo  2) KEEP THIS WINDOW OPEN while dubbing.
echo  3) If it disconnects, just run this file again.
echo ============================================================
echo.
ssh -N -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes -L 18000:127.0.0.1:8000 root@66.179.242.94
echo.
echo Tunnel closed. Press any key to exit.
pause >nul
