@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -X utf8 -m utils.windows_postgres
if errorlevel 1 (
 echo Migration did not finish. Keep this window open for diagnosis.
) else (
 echo PostgreSQL migration verified. You can close this window.
)
pause
