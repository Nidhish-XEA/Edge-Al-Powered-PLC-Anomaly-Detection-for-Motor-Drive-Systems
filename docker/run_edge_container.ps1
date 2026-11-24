<#
.SYNOPSIS
    Build the edge-runner Docker image and start it with resource limits.

.DESCRIPTION
    Builds the Motor-Anomaly-Detection Docker image (from docker/Dockerfile),
    then runs edge_runner.py inside the container with:
      - 1 CPU core limit  (--cpus=1)
      - 512 MB memory cap (--memory=512m)
      - bridge network (host.docker.internal resolves to host)
      - results/demo/ bind-mounted so live.csv lands on the host

    The host PLC simulator must be running first:
        python src/plc/plc_simulator.py --host 0.0.0.0 --port 5020

.PARAMETER Speed
    Replay speed multiplier passed to edge_runner.py (default: 4).

.PARAMETER Playlist
    Comma-separated bearing playlist (default: K005,KA04,KB23,K006,KA16).

.PARAMETER Loop
    If set, the container loops the playlist indefinitely.

.PARAMETER NoPLC
    If set, disables Modbus PLC writes inside the container.

.EXAMPLE
    .\docker\run_edge_container.ps1
    .\docker\run_edge_container.ps1 -Speed 8 -Loop
    .\docker\run_edge_container.ps1 -NoPLC
#>

param(
    [double] $Speed    = 4,
    [string] $Playlist = "test",
    [switch] $Loop,
    [switch] $NoPLC
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ── resolve project root (parent of this script's directory) ──────────────────
$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir

# ── ensure Docker is on PATH ──────────────────────────────────────────────────
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    $env:Path += ";C:\Program Files\Docker\Docker\resources\bin"
}

# ── build image ───────────────────────────────────────────────────────────────
Write-Host "==> Building Docker image: motor-edge-runner" -ForegroundColor Cyan
docker build -t motor-edge-runner -f "$ProjectRoot\docker\Dockerfile" "$ProjectRoot"
if ($LASTEXITCODE -ne 0) { throw "docker build failed (exit $LASTEXITCODE)" }

# ── prepare host results/demo directory ──────────────────────────────────────
$DemoDir = "$ProjectRoot\results\demo"
if (-not (Test-Path $DemoDir)) { New-Item -ItemType Directory -Path $DemoDir | Out-Null }

# ── assemble runner arguments ─────────────────────────────────────────────────
$TzOffset = [System.DateTimeOffset]::Now.ToString("zzz")

$RunnerArgs = @(
    "--playlist", $Playlist,
    "--speed",    $Speed,
    "--host",     "host.docker.internal",
    "--port",     "5020"
)
if ($Loop)  { $RunnerArgs += "--loop"   }
if ($NoPLC) { $RunnerArgs += "--no-plc" }

# ── run container ─────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "==> Starting container edge_runner" -ForegroundColor Cyan
Write-Host "    CPUs : 1  |  Memory : 512m  |  Speed : ${Speed}x" -ForegroundColor Yellow
Write-Host "    PLC  : $(if ($NoPLC) { 'disabled' } else { 'host.docker.internal:5020' })" -ForegroundColor Yellow
Write-Host "    Mount: ${DemoDir} -> /results/demo" -ForegroundColor Yellow
Write-Host ""

docker run --rm `
    --name edge_runner `
    --cpus=1 `
    --memory=512m `
    -e EDGE_CPUS=1 `
    -e EDGE_MEM=512m `
    -e EDGE_TZ_OFFSET="$TzOffset" `
    --network bridge `
    --add-host "host.docker.internal:host-gateway" `
    -v "${DemoDir}:/results/demo" `
    -v "$ProjectRoot\docker\data:/app/docker/data:ro" `
    motor-edge-runner `
    python docker/edge_runner.py @RunnerArgs

Write-Host ""
Write-Host "==> Container finished." -ForegroundColor Green
