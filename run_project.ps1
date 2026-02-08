# PowerShell script to run the AQI Forecast project

Write-Host "=== AQI Forecast Project Runner ===" -ForegroundColor Cyan

# Change to project directory
$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $projectDir) {
    $projectDir = Get-Location
}
Set-Location $projectDir
Write-Host "Working directory: $projectDir" -ForegroundColor Gray

# Check if virtual environment exists
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv .venv
}

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& ".venv\Scripts\Activate.ps1"

# Install/upgrade dependencies
Write-Host "Installing dependencies..." -ForegroundColor Yellow
pip install -q --upgrade pip
pip install -q -r requirements.txt

# Check if model exists
if (-not (Test-Path "models\model.joblib")) {
    Write-Host "`nModel not found. Training model..." -ForegroundColor Yellow
    python src/train_model.py
    Write-Host "Model training completed!`n" -ForegroundColor Green
} else {
    Write-Host "Model found. Skipping training.`n" -ForegroundColor Green
}

# Start API in background
Write-Host "Starting FastAPI server on http://localhost:8000..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$projectDir'; .venv\Scripts\Activate.ps1; uvicorn src.api.main:app --host 0.0.0.0 --port 8000" -WindowStyle Minimized

# Wait a bit for API to start
Start-Sleep -Seconds 3

# Start Streamlit UI
Write-Host "Starting Streamlit UI on http://localhost:8501..." -ForegroundColor Cyan
Write-Host "`n=== Services Running ===" -ForegroundColor Green
Write-Host "API: http://localhost:8000" -ForegroundColor White
Write-Host "UI:  http://localhost:8501" -ForegroundColor White
Write-Host "`nPress Ctrl+C to stop the UI (API will continue running)" -ForegroundColor Yellow
Write-Host ""

streamlit run frontend/streamlit_app.py --server.port 8501

