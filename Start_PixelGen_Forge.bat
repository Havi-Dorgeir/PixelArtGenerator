@echo off
setlocal EnableDelayedExpansion
title PixelGen Forge — Retro Pixel-Art Studio
cd /d "%~dp0"

echo ========================================================
echo   PIXELGEN FORGE — Local Pixel-Art Studio (Desktop Mode)
echo ========================================================
echo.

:: 1. Zero-setup bootstrap for non-programmers (auto-installs uv + dependencies on first run)
if not exist ".venv\Scripts\pixelgen.exe" (
    echo [1/3] First-time setup detected. Checking uv package manager...
    where uv >nul 2>&1
    if errorlevel 1 (
        echo Installing uv automatically...
        powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
    )
    echo [2/3] Installing Python environment and dependencies (first run takes 1-2 min)...
    uv sync
    if errorlevel 1 (
        echo [ERROR] Setup failed. Please install Python 3.12+ or uv from https://docs.astral.sh/uv/
        pause
        exit /b 1
    )
)

:: 2. Launch local FastAPI server (or reuse if already running on port 8765)
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }"
if errorlevel 1 (
    echo [3/3] Starting PixelGen Forge server on http://127.0.0.1:8765 ...
    start "PixelGen Forge Server" /min ".venv\Scripts\pixelgen.exe" ui --no-open --port 8765
    echo Waiting for server to become ready...
    powershell -NoProfile -Command "$ok=$false; for($i=0;$i -lt 60;$i++){ try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8765/api/health' -TimeoutSec 2; if($r.StatusCode -eq 200){ $ok=$true; break } } catch {}; Start-Sleep -Milliseconds 700 }; if(-not $ok){ exit 1 }"
    if errorlevel 1 (
        echo [ERROR] Server did not start in time. Check the minimized 'PixelGen Forge Server' window.
        pause
        exit /b 1
    )
) else (
    echo PixelGen Forge server is already running on http://127.0.0.1:8765 !
)

:: 3. Open as a clean native-style Desktop App Window (Edge/Chrome --app), fallback to default browser
set "APP_URL=http://127.0.0.1:8765"
if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" (
    start "" "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" --app=%APP_URL% --window-size=1440,900
    exit /b 0
)
if exist "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" (
    start "" "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" --app=%APP_URL% --window-size=1440,900
    exit /b 0
)
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" (
    start "" "%ProgramFiles%\Google\Chrome\Application\chrome.exe" --app=%APP_URL% --window-size=1440,900
    exit /b 0
)
if exist "%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe" (
    start "" "%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe" --app=%APP_URL% --window-size=1440,900
    exit /b 0
)

start "" "%APP_URL%"
exit /b 0
