@echo off
setlocal
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [PhotoCut] 未找到虚拟环境 .venv
    echo 请先在项目目录执行:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -e .
    echo.
    pause
    exit /b 1
)

if "%~1"=="" (
    "%PY%" -m photocut annotate
) else (
    "%PY%" -m photocut %*
)

set "ERR=%ERRORLEVEL%"
if %ERR% neq 0 (
    echo.
    echo [PhotoCut] 命令失败，退出码 %ERR%
    pause
    exit /b %ERR%
)

endlocal
