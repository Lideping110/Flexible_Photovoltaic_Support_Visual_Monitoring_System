@echo off
setlocal
cd /d "%~dp0"
uv run --locked --extra postgres --extra mqtt python -X utf8 -m utils.dingtalk_images
if errorlevel 1 pause
