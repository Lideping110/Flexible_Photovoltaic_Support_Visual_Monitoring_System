@echo off
setlocal
cd /d "%~dp0"
uv run --locked --extra postgres python -X utf8 -m utils.dingtalk_images
if errorlevel 1 pause
