@echo off
cd /d "%~dp0"
uv run --locked --extra studio python -m narracut.studio.desktop %*
if errorlevel 1 pause
