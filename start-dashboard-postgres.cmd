@echo off
setlocal
cd /d "%~dp0"
if not exist "local_state\monitoring\postgres.active\connection.dpapi" (
  echo PostgreSQL profile missing. Dashboard not started.
  pause
  exit /b 1
)
if exist "local_state\monitoring\postgres.pending" (
  echo PostgreSQL migration pending. Dashboard not started.
  pause
  exit /b 1
)
uv run --locked --extra postgres --extra mqtt python -X utf8 dashboard.py --config config.yaml --host 127.0.0.1 --port 8023
if errorlevel 1 pause
