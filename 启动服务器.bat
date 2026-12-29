@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ================================================
echo   Diabetes Early-Warning Demo / 糖尿病预警演示系统
echo   Starting... open: http://127.0.0.1:5000
echo   Close this window to stop the server.
echo ================================================
".venv\Scripts\python.exe" "app\app.py"
pause
