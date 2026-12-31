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
if not defined PY (
  echo 未找到 Python，请先安装 Python 3.10+ 或创建 .venv。
  pause
  exit /b 1
)
echo ==========================================
echo   Batch add courses to the ASR queue
echo ==========================================
echo.
echo   batch_add "D:/Courses/*.mp4"
echo   batch_add "D:/Courses" --at 22:30
echo   batch_add --status
echo.
"%PY%" batch_add.py %*
echo.
pause
