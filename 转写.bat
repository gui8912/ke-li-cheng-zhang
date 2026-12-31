@echo off
chcp 65001 >nul
setlocal

set "PY="
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "D:\AI\venvs\klcz-gpu\Scripts\python.exe" set "PY=D:\AI\venvs\klcz-gpu\Scripts\python.exe"
if not defined PY if exist "C:\Users\guiker\.workbuddy\binaries\python\envs\default\Scripts\python.exe" set "PY=C:\Users\guiker\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY ( where py >nul 2>nul && set "PY=py" )
set "HERE=%~dp0"

if defined PY goto :pyok
echo 未找到 Python，请先安装 Python 3.10+ 或创建 .venv。
pause
exit /b 1

:pyok
if "%~1"=="" (
  echo.
  echo   Drug-Regulatory Course Transcript Tool
  echo   ----------------------------------------
  echo   Usage: drag an audio/video file onto this bat
  echo           or:  transcribe.bat "D:\course\lecture01.mp4"
  echo.
  pause
  exit /b 0
)

echo Processing: %~1
echo.
"%PY%" "%HERE%transcribe.py" -i "%~1" --clean

echo.
echo Done. Output in %HERE%out\
pause
