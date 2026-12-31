@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

REM Python 探测顺序：项目内 .venv → 开发机 GPU 环境(若存在) → 系统 PATH(python/py)。
REM 本机无 .venv 时仍命中 klcz-gpu，行为不变；普通笔记本回退到系统 Python。
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "D:\AI\venvs\klcz-gpu\Scripts\python.exe" set "PY=D:\AI\venvs\klcz-gpu\Scripts\python.exe"
if not defined PY if exist "C:\Users\guiker\.workbuddy\binaries\python\envs\default\Scripts\python.exe" set "PY=C:\Users\guiker\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  where py >nul 2>nul && set "PY=py"
)
if not defined PY (
  echo 未找到 Python。请先安装 Python 3.10+，或在项目目录创建 .venv 后重试。
  pause
  exit /b 1
)

:ok
echo.
echo   Drug-Regulatory Course Speech-to-Subtitle
echo   Starting web UI...
echo   URL: see the line below (default 7870, picks a free port if busy)
echo   Close this window to stop the service.
echo.
"%PY%" server.py
pause
