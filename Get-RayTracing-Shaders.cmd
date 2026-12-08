@echo off
rem Gets the replacement shaders host ray tracing needs from larp's GitHub (gamingwithhomie/larp,
rem GPL-3.0-or-later) and compiles them into shader-replace\ in this folder. Needs git and the Windows SDK
rem (dxc.exe). Run it once. This repository does not contain them (docs/asset-policy.md). Without them the
rem game runs as before, without host ray tracing.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\get-ray-tracing-shaders.ps1" %*
echo.
pause
