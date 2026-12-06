@echo off
setlocal
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
if "%~1"=="" (
  "%PYTHON%" "%~dp0scripts\nimbusctl.py" status
) else (
  "%PYTHON%" "%~dp0scripts\nimbusctl.py" %*
)
