@echo off
setlocal

REM ============================================================================
REM MLLab - One-Click Launcher for Windows
REM Double-click this file from any location to start the full MLLab application.
REM ============================================================================

set "REPO=%~dp0"
set "VENV=%REPO%venv"
set "PYTHON=%VENV%\Scripts\python.exe"
set "BACKEND_DIR=%REPO%backend"
set "FRONTEND_DIR=%REPO%frontend"
set "BACKEND_PORT=8000"
set "FRONTEND_PORT=3000"
set "MAX_WAIT=60"

echo.
echo ==========================================
echo   MLLab : Interactive ML Playground
echo ==========================================
echo.

REM 1. Check and Setup Python virtual environment
if not exist "%PYTHON%" (
    echo [WARN] Python virtual environment not found. Setting up venv now...
    echo        [this may take 1-2 minutes on first run]
    python --version >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Python is not installed or not in your PATH.
        echo         Please install Python 3.10+ from https://python.org and add it to PATH.
        pause
        exit /b 1
    )
    python -m venv "%VENV%"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment in "%VENV%".
        pause
        exit /b 1
    )
    echo [*] Installing backend dependencies...
    "%PYTHON%" -m pip install --upgrade pip >nul 2>&1
    "%PYTHON%" -m pip install -r "%BACKEND_DIR%\requirements.txt"
    if errorlevel 1 (
        echo [ERROR] Failed to install backend dependencies.
        pause
        exit /b 1
    )
    echo [OK] Backend virtual environment created and dependencies installed
) else (
    echo [OK] Python venv found
)

REM 2. Verify backend files
if not exist "%BACKEND_DIR%\app\main.py" (
    echo [ERROR] Backend not found: %BACKEND_DIR%\app\main.py
    pause
    exit /b 1
)
echo [OK] Backend files found

REM 3. Check and Setup Frontend dependencies
if not exist "%FRONTEND_DIR%\node_modules" (
    echo [WARN] Frontend dependencies missing. Installing now...
    echo        [this may take a couple minutes on first run]
    npm --version >nul 2>&1
    if errorlevel 1 (
        echo [ERROR] Node.js / npm is not installed or not in your PATH.
        echo         Please install Node.js 18+ from https://nodejs.org.
        pause
        exit /b 1
    )
    pushd "%FRONTEND_DIR%"
    call npm install
    if errorlevel 1 (
        echo [ERROR] npm install failed.
        popd
        pause
        exit /b 1
    )
    popd
    echo [OK] Frontend dependencies installed
) else (
    echo [OK] Frontend dependencies found
)

REM 4. Check for port conflicts
netstat -ano 2>nul | findstr ":%BACKEND_PORT% " | findstr "LISTENING" >nul
if not errorlevel 1 (
    echo [WARN] Port %BACKEND_PORT% is already in use. Continuing anyway...
)

netstat -ano 2>nul | findstr ":%FRONTEND_PORT% " | findstr "LISTENING" >nul
if not errorlevel 1 (
    echo [WARN] Port %FRONTEND_PORT% is already in use. Continuing anyway...
)

REM 5. Start FastAPI backend
echo.
echo [*] Starting FastAPI backend on http://127.0.0.1:%BACKEND_PORT% ...
start "MLLab Backend (port %BACKEND_PORT%)" /d "%BACKEND_DIR%" cmd /k ""%PYTHON%" -m uvicorn app.main:app --host 127.0.0.1 --port %BACKEND_PORT%"

REM 6. Start Next.js frontend
echo [*] Starting Next.js frontend on http://localhost:%FRONTEND_PORT% ...
start "MLLab Frontend (port %FRONTEND_PORT%)" /d "%FRONTEND_DIR%" cmd /k npm run dev

REM 7. Poll until services are ready
echo.
echo [*] Waiting for services to be ready (up to %MAX_WAIT%s)...
set /a attempts=0
:wait_loop
    set /a attempts+=1
    if %attempts% gtr %MAX_WAIT% (
        echo [WARN] Timed out waiting for automatic readiness confirmation.
        echo        Check the "MLLab Backend" and "MLLab Frontend" terminal windows.
        goto open_browser
    )

    powershell -nologo -noprofile -command "$s = $false; try { $r = Invoke-WebRequest -Uri 'http://localhost:%FRONTEND_PORT%' -TimeoutSec 2 -UseBasicParsing -EA Stop; if ($r.StatusCode -eq 200) { $s = $true } } catch { try { $r2 = Invoke-WebRequest -Uri 'http://127.0.0.1:%FRONTEND_PORT%' -TimeoutSec 2 -UseBasicParsing -EA Stop; if ($r2.StatusCode -eq 200) { $s = $true } } catch {} }; if ($s) { exit 0 } else { exit 1 }" >nul 2>&1
    if not errorlevel 1 goto frontend_ready

    ping 127.0.0.1 -n 3 >nul
    goto wait_loop

:frontend_ready
echo [OK] Frontend and Backend are ready!

:open_browser
REM 8. Open browser
echo [*] Opening http://localhost:%FRONTEND_PORT% in your browser...
start "" "http://localhost:%FRONTEND_PORT%"

echo.
echo ==========================================
echo   MLLab is running!
echo   Backend:  http://127.0.0.1:%BACKEND_PORT%
echo   Frontend: http://localhost:%FRONTEND_PORT%
echo.
echo   Close the two server windows to stop.
echo ==========================================
echo.

endlocal
