@echo off
setlocal EnableDelayedExpansion
title PixelGen Forge — Browser Mode
cd /d "%~dp0"

echo ========================================================
echo   PIXELGEN FORGE — Local Pixel-Art Studio (Browser Mode)
echo ========================================================
echo.

if not exist ".venv\Scripts\pixelgen.exe" (
    echo [1/3] First-time setup detected. Checking uv package manager...
    where uv >nul 2>&1
    if errorlevel 1 (
        echo Installing uv automatically...
        powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
    )
    echo [2/3] Installing dependencies...
    uv sync
    if errorlevel 1 (
        echo [ERROR] Setup failed. Please install uv from https://docs.astral.sh/uv/
        pause
        exit /b 1
    )
)

powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if errorlevel 1 (
    echo [3/3] Starting PixelGen Forge server on http://127.0.0.1:8765 ...
    start "PixelGen Forge Server" /min ".venv\Scripts\pixelgen.exe" ui --no-open --port 8765
    powershell -NoProfile -Command "for($i=0;$i -lt 60;$i++){ try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 2; if($r.StatusCode -eq 200){ break } } catch {}; Start-Sleep -Milliseconds 700 }"
)

start "" "http://127.0.0.1:8765"
exit /b 0
