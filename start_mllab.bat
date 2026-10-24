@echo off
setlocal enabledelayedexpansion

:: ============================================================================
:: MLLab — One-Click Launcher for Windows
:: Double-click this file from any location to start the full MLLab application.
::
:: FIRST-TIME SETUP — run this once in a terminal:
::   python -m venv venv
::   venv\Scripts\pip install -r backend\requirements.txt
::   cd frontend && npm install && cd ..
:: ============================================================================

set "REPO=%~dp0"
set "VENV=%REPO%venv"
set "PYTHON=%VENV%\Scripts\python.exe"
set "BACKEND_DIR=%REPO%backend"
set "FRONTEND_DIR=%REPO%frontend"
set "BACKEND_PORT=8000"
set "FRONTEND_PORT=3000"
set "MAX_WAIT=60"

echo.
echo  ==========================================
echo    MLLab ^| Interactive ML Playground
echo  ==========================================
echo.

:: ── 1. Check Python venv ─────────────────────────────────────────────────────
if not exist "%PYTHON%" (
    echo [ERROR] Python virtual environment not found.
    echo.
    echo  Run these commands from the project root first:
    echo.
    echo    python -m venv venv
    echo    venv\Scripts\pip install -r backend\requirements.txt
    echo.
    pause
    exit /b 1
)
echo [OK] Python venv found

:: ── 2. Verify project files ───────────────────────────────────────────────────
if not exist "%BACKEND_DIR%\app\main.py" (
    echo [ERROR] Backend not found: %BACKEND_DIR%\app\main.py
    pause
    exit /b 1
)
echo [OK] Backend files found

if not exist "%FRONTEND_DIR%\node_modules" (
    echo [WARN] Frontend dependencies missing. Installing now...
    echo        (this may take a minute on first run)
    pushd "%FRONTEND_DIR%"
    call npm install
    if errorlevel 1 (
        echo [ERROR] npm install failed. Check Node.js is installed.
        pause
        exit /b 1
    )
    popd
    echo [OK] Frontend dependencies installed
) else (
    echo [OK] Frontend dependencies found
)

:: ── 3. Check for port conflicts ───────────────────────────────────────────────
netstat -ano 2>nul | findstr ":%BACKEND_PORT% " | findstr "LISTENING" >nul
if not errorlevel 1 (
    echo [WARN] Port %BACKEND_PORT% is already in use. Continuing anyway...
)

netstat -ano 2>nul | findstr ":%FRONTEND_PORT% " | findstr "LISTENING" >nul
if not errorlevel 1 (
    echo [WARN] Port %FRONTEND_PORT% is already in use. Continuing anyway...
)

:: ── 4. Start FastAPI backend ──────────────────────────────────────────────────
echo.
echo [*] Starting FastAPI backend on http://127.0.0.1:%BACKEND_PORT% ...
start "MLLab Backend (port %BACKEND_PORT%)" cmd /k "cd /d "%BACKEND_DIR%" && "%PYTHON%" -m uvicorn app.main:app --host 127.0.0.1 --port %BACKEND_PORT%"

:: ── 5. Start Next.js frontend ─────────────────────────────────────────────────
echo [*] Starting Next.js frontend on http://127.0.0.1:%FRONTEND_PORT% ...
start "MLLab Frontend (port %FRONTEND_PORT%)" cmd /k "cd /d "%FRONTEND_DIR%" && npm run dev"

:: ── 6. Poll until frontend is ready ──────────────────────────────────────────
echo.
echo [*] Waiting for frontend to be ready (up to %MAX_WAIT%s)...
set /a attempts=0
:wait_loop
    set /a attempts+=1
    if %attempts% gtr %MAX_WAIT% (
        echo [ERROR] Frontend did not start within %MAX_WAIT% seconds.
        echo         Check the "MLLab Frontend" terminal window for errors.
        pause
        exit /b 1
    )
    powershell -nologo -noprofile -command "try { Invoke-WebRequest -Uri 'http://localhost:%FRONTEND_PORT%' -TimeoutSec 2 -UseBasicParsing -EA Stop | Out-Null; exit 0 } catch { exit 1 }" >nul 2>&1
    if not errorlevel 1 goto frontend_ready
    timeout /t 2 /nobreak >nul
    goto wait_loop

:frontend_ready
echo [OK] Frontend is ready!

:: ── 7. Open browser ───────────────────────────────────────────────────────────
echo [*] Opening http://localhost:%FRONTEND_PORT% in your browser...
start "" "http://localhost:%FRONTEND_PORT%"

echo.
echo  ==========================================
echo    MLLab is running!
echo    Backend:  http://localhost:%BACKEND_PORT%
echo    Frontend: http://localhost:%FRONTEND_PORT%
echo.
echo    Close the two server windows to stop.
echo  ==========================================
echo.

endlocal
