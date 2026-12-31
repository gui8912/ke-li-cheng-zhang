@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "D:\AI\venvs\klcz-gpu\Scripts\python.exe" set "PY=D:\AI\venvs\klcz-gpu\Scripts\python.exe"
if not defined PY if exist "C:\Users\guiker\.workbuddy\binaries\python\envs\default\Scripts\python.exe" set "PY=C:\Users\guiker\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY ( where py >nul 2>nul && set "PY=py" )

if defined PY goto :ok
echo 未找到 Python，请先安装 Python 3.10+ 或创建 .venv。
pause
exit /b 1

:ok
echo.
echo   Drug-Regulatory Course Speech-to-Subtitle
echo   Starting web UI...
echo   URL: see the line below (default 7870, picks a free port if busy)
echo   Close this window to stop the service.
echo.
"%PY%" server.py
pause
