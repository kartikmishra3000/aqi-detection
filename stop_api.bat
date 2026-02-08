@echo off
echo Stopping processes on port 8000...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr :8000') do (
    echo Killing process %%a
    taskkill /F /PID %%a >nul 2>&1
)
echo Done. Port 8000 should now be free.
pause

