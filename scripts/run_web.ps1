<#
.SYNOPSIS
Launch the local ChunkXRay FastAPI engine (127.0.0.1:8000) and Next.js web app (localhost:3000).
#>
param(
    [int]$ApiPort = 8000,
    [int]$WebPort = 3000
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvExe = Join-Path $RepoRoot ".venv\Scripts\chunkxray.exe"
$WebDir = Join-Path $RepoRoot "web"
$WebNodeModules = Join-Path $WebDir "node_modules"

if (-not (Test-Path $VenvExe)) {
    Write-Error "Python virtual environment executable not found at $VenvExe. Create .venv and run pip install -e '.[dev]' first."
    exit 1
}

if (-not (Test-Path $WebNodeModules)) {
    Write-Host "Installing Next.js dependencies inside web/ (first-time setup)..." -ForegroundColor Yellow
    Push-Location $WebDir
    try {
        npm install
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    finally {
        Pop-Location
    }
}

Write-Host "`nStarting ChunkXRay Local Engine on http://127.0.0.1:$ApiPort ..." -ForegroundColor Cyan
$ApiProc = Start-Process -FilePath $VenvExe `
    -ArgumentList "serve", "--host", "127.0.0.1", "--port", "$ApiPort" `
    -WorkingDirectory $RepoRoot `
    -NoNewWindow `
    -PassThru

try {
    Start-Sleep -Seconds 2
    if ($ApiProc.HasExited) {
        Write-Error "Local Python API server exited early with code $($ApiProc.ExitCode)."
        exit 1
    }

    Write-Host "Starting Next.js Live Lab UI on http://localhost:$WebPort ..." -ForegroundColor Green
    Write-Host "Press Ctrl + C to stop both servers cleanly.`n"

    $env:NEXT_PUBLIC_CHUNKXRAY_API = "http://127.0.0.1:$ApiPort"
    Push-Location $WebDir
    try {
        npx next dev --port $WebPort
    }
    finally {
        Pop-Location
    }
}
finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Write-Host "`nStopping ChunkXRay Local Engine (PID $($ApiProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue
    }
}
