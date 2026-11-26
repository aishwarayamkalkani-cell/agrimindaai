@echo off
cd /d "%~dp0backend"
if not exist .venv (echo Run setup-windows.bat first. & pause & exit /b 1)
call .venv\Scripts\activate.bat
echo === Automated tests (offline, local Groq stand-in server) ===
python -m pytest -q tests
echo.
if "%GROQ_API_KEY%"=="" (
  for /f "tokens=1,* delims==" %%a in ('findstr /b "GROQ_API_KEY=" .env 2^>nul') do set GROQ_API_KEY=%%b
)
echo === Genuine Groq check (real requests with your FREE key - 6 short calls) ===
python scripts\groq_check.py
echo.
echo Report written to backend\groq_check_report.md
pause
