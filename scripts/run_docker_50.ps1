# Run 50 real Docker containers once Docker Desktop is installed on D:
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Error "Docker kurulu degil. Once WSL2 + Docker Desktop'i D: diskine kurun (C: diskinde yer az)."
    exit 1
}

python scripts/generate_compose.py
docker compose build iot-dev-00
docker compose up -d
Write-Host "50 IoT container baslatildi; coordinator sonucu ./results/docker_50dev altina yazilir."
docker compose logs -f coordinator
