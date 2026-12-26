@echo off
cd /d "%~dp0"
echo Creating Desktop shortcut for PixelGen Forge...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\PixelGen Forge.lnk'); $s.TargetPath = '%~dp0Start_PixelGen_Forge.bat'; $s.WorkingDirectory = '%~dp0'; $s.IconLocation = '%~dp0assets\icon\pixelgen_forge.ico'; $s.Description = 'PixelGen Forge — Retro Pixel-Art Studio'; $s.Save()"
echo Done! Shortcut 'PixelGen Forge' created on your Desktop.
pause
