@echo off
setlocal EnableDelayedExpansion
set "OPENBLAS_NUM_THREADS=1"
set "APP_DIR=%~dp0"
set "VENV_PY=%APP_DIR%.venv\Scripts\python.exe"
set "JASONIFIER_PYTHON="

rem 1. Prefer bundled portable Python if present
if exist "%APP_DIR%python\python.exe" (
    set "JASONIFIER_PYTHON=%APP_DIR%python\python.exe"
    goto :check_deps
)

rem 2. Prefer local .venv if already created and working
if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>nul
    if not errorlevel 1 (
        set "JASONIFIER_PYTHON=%VENV_PY%"
        goto :check_deps
    )
)

rem 3. Find a real 64-bit Python 3.10+ on this PC (ignoring broken WindowsApps stubs)
call :find_sys_python
if not defined SYS_PY (
    echo.
    echo [Jasonifier] Python 3.10+ ^(64-bit^) was not found on this PC.
    where winget >nul 2>nul
    if not errorlevel 1 (
        echo [Jasonifier] Installing Python 3.12 automatically via winget...
        winget install -e --id Python.Python.3.12 --scope user --accept-source-agreements --accept-package-agreements
        call :find_sys_python
    )
)
if not defined SYS_PY (
    echo.
    echo [Jasonifier] Could not find or auto-install Python 3.10+ ^(64-bit^).
    echo Please install Python 3.12 ^(64-bit^) from https://www.python.org/downloads/
    echo ^(check "Add python.exe to PATH"^), then double-click Jasonifier.cmd again.
    echo.
    pause
    exit /b 1
)

echo [Jasonifier] First-time setup: creating local .venv using !SYS_PY!...
!SYS_PY! -m venv "%APP_DIR%.venv"
if errorlevel 1 (
    echo [Jasonifier] Failed to create .venv.
    pause
    exit /b 1
)
set "JASONIFIER_PYTHON=%VENV_PY%"

:check_deps
"%JASONIFIER_PYTHON%" -c "import numpy, scipy, PIL, deflate, zopfli.zlib, tkinter" >nul 2>nul
if errorlevel 1 (
    echo [Jasonifier] Installing required Python packages ^(numpy, scipy, pillow, deflate, zopfli^)...
    "%JASONIFIER_PYTHON%" -m pip install --upgrade pip --disable-pip-version-check
    "%JASONIFIER_PYTHON%" -m pip install -r "%APP_DIR%requirements.txt" --disable-pip-version-check
    if errorlevel 1 (
        echo.
        echo [Jasonifier] Failed to install dependencies. Check your internet connection and retry.
        pause
        exit /b 1
    )
)

:run
"%JASONIFIER_PYTHON%" "%APP_DIR%editor.py" %*
if errorlevel 1 pause
exit /b %ERRORLEVEL%

:find_sys_python
set "SYS_PY="
rem Try py launcher first
py -3 -c "import sys, struct; assert sys.version_info >= (3, 10) and struct.calcsize('P') == 8" >nul 2>nul
if not errorlevel 1 (
    set "SYS_PY=py -3"
    exit /b 0
)
rem Try python on PATH (verify it is real 64-bit 3.10+, not Windows Store stub)
python -c "import sys, struct; assert sys.version_info >= (3, 10) and struct.calcsize('P') == 8" >nul 2>nul
if not errorlevel 1 (
    set "SYS_PY=python"
    exit /b 0
)
rem Scan standard per-user and system Python install folders even if not on PATH
for %%V in (313 312 311 310) do (
    for %%D in ("%LOCALAPPDATA%\Programs\Python\Python%%V" "C:\Program Files\Python%%V" "C:\Python%%V") do (
        if exist "%%~D\python.exe" (
            "%%~D\python.exe" -c "import sys, struct; assert sys.version_info >= (3, 10) and struct.calcsize('P') == 8" >nul 2>nul
            if not errorlevel 1 (
                set "SYS_PY="%%~D\python.exe""
                exit /b 0
            )
        )
    )
)
exit /b 1
