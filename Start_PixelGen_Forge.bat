@echo off
title PixelGen Forge — Retro Pixel-Art Studio
cd /d "%~dp0"
if not exist ".venv\Scripts\pixelgen.exe" (
    echo [ERROR] .venv\Scripts\pixelgen.exe not found. Run "uv sync" first.
    pause
    exit /b 1
)
echo Starting PixelGen Forge at http://127.0.0.1:8765 ...
".venv\Scripts\pixelgen.exe" ui --port 8765
pause
