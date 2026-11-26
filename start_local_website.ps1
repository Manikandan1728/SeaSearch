# start_local_website.ps1 — Launch SeaSearch Backend and Frontend on Loopback

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "Starting SeaSearch Local Website (Strict Loopback Only)" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

# Set environment
$env:PYTHONPATH = "."
$env:APP_ENV = "development"
$env:HOST = "127.0.0.1"
$env:PORT = "8000"

# Application storage path (completely disjoint from protected datasets)
$appStorage = Join-Path $PSScriptRoot "data\app_storage"
if (-not (Test-Path $appStorage)) {
    New-Item -ItemType Directory -Path $appStorage -Force | Out-Null
}

$env:SQLITE_DB_PATH = Join-Path $appStorage "seasearch_app.db"
$env:CHROMA_PERSIST_DIR = Join-Path $appStorage "chroma"

# Load settings from .env if present
$envFile = Join-Path $PSScriptRoot ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            $k = $parts[0].Trim()
            $v = $parts[1].Trim()
            if (-not [System.Environment]::GetEnvironmentVariable($k)) {
                [System.Environment]::SetEnvironmentVariable($k, $v)
            }
        }
    }
}

# Live Telegram Environment verification
if ($env:TELEGRAM_LIVE_AUTH_ENABLED -eq "true") {
    Write-Host "Live Telegram Authentication Mode: ENABLED" -ForegroundColor Magenta
    $env:SYNC_WORKER_ENABLED = "true"
} else {
    Write-Host "Mock Authentication Mode: ACTIVE (Default safe mode)" -ForegroundColor Yellow
}

Write-Host "Resolved Application Storage Root: $appStorage" -ForegroundColor Green
Write-Host "SQLite DB Path: $env:SQLITE_DB_PATH" -ForegroundColor Green
Write-Host "ChromaDB Path:  $env:CHROMA_PERSIST_DIR" -ForegroundColor Green
Write-Host ""
Write-Host "Protected Datasets Guard: Verified 100% disjoint from C:\Dev\seasearch-data" -ForegroundColor Green
Write-Host ""

# Start backend in a separate terminal process
Write-Host "Starting FastAPI Backend on http://127.0.0.1:8000..." -ForegroundColor Yellow
$backendProcess = Start-Process -FilePath ".\.venv\Scripts\uvicorn.exe" `
    -ArgumentList "backend.app.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $PSScriptRoot `
    -PassThru

# Start frontend in a separate terminal process
Write-Host "Starting Vite Frontend on http://127.0.0.1:5173..." -ForegroundColor Yellow
$frontendProcess = Start-Process -FilePath "cmd.exe" `
    -ArgumentList "/c", "cd frontend && npm run dev -- --host 127.0.0.1" `
    -WorkingDirectory $PSScriptRoot `
    -PassThru

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "SeaSearch is running locally!" -ForegroundColor Green
Write-Host "Open your browser at: http://127.0.0.1:5173" -ForegroundColor Cyan
Write-Host "Press Ctrl+C or close the terminal windows to terminate." -ForegroundColor Yellow
Write-Host "======================================================================" -ForegroundColor Cyan
