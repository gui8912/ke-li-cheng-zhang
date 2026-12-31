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
echo.
echo ============================================================
echo   Self check: python / deps / models / terms / service
echo ============================================================
"%PY%" tools\selfcheck.py %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" (
  echo [FAIL] Some required checks failed.
  echo Report: out\_selfcheck.json
  pause
) else (
  echo [OK] All required checks passed.
  echo Report: out\_selfcheck.json
  timeout /t 3 >nul 2>nul
)
endlocal & exit /b %RC%
