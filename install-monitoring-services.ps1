# Run in elevated PowerShell as the original monitoring deployment account.
[CmdletBinding()]
param([switch]$EnableManual, [switch]$IncludeDingTalkImages, [string]$FFmpeg, [string]$MediaMTX)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run elevated PowerShell as the original DPAPI deployment account.'
}
$nssm = (Resolve-Path -LiteralPath "$root\nssm-2.24\win64\nssm.exe").Path
$definitions = @(
    @{ Name = 'PV-Monitor-Gateway'; Arguments = '-X utf8 -u camera_manager.py'; Grace = 25000 },
    @{ Name = 'PV-Monitor-Algorithm'; Arguments = '-X utf8 -u -m utils.algorithm_node --config config.yaml'; Grace = 80000 },
    @{ Name = 'PV-Monitor-Dashboard'; Arguments = '-X utf8 -u dashboard.py --config config.yaml --host 127.0.0.1 --port 8023 --require-split'; Grace = 15000 }
)
if ($IncludeDingTalkImages) {
    $definitions += @{ Name = 'PV-Monitor-Images'; Arguments = '-X utf8 -u -m utils.dingtalk_images'; Grace = 10000 }
}
function Invoke-Nssm([string[]]$Arguments) {
    & $nssm @Arguments
    if ($LASTEXITCODE -ne 0) { throw "NSSM failed: $($Arguments -join ' ')" }
}
if ($EnableManual) {
    foreach ($def in $definitions) {
        $name = $def.Name
        $service = Get-CimInstance Win32_Service -Filter "Name='$name'"
        if (-not $service -or $service.State -ne 'Stopped' -or $service.StartMode -notin @('Disabled','Manual') -or $service.PathName.Trim('"') -ine $nssm) {
            throw "Not a stopped monitoring service managed by this NSSM: $name"
        }
        $account = $service.StartName -replace '^\.\\', "$env:COMPUTERNAME\"
        $sid = [Security.Principal.NTAccount]::new($account).Translate([Security.Principal.SecurityIdentifier])
        if ($sid.Value -ne $identity.User.Value) { throw "Set the Log On account of $name to $($identity.Name) first." }
    }
    foreach ($def in $definitions) { Invoke-Nssm @('set', $def.Name, 'Start', 'SERVICE_DEMAND_START') }
    Write-Host 'Registered for manual startup. No service was started.'
    return
}
foreach ($def in $definitions) {
    if (Get-Service -Name $def.Name -ErrorAction SilentlyContinue) { throw "Service already exists: $($def.Name). Nothing overwritten." }
}
$python = (Resolve-Path -LiteralPath "$root\.venv\Scripts\python.exe").Path
foreach ($scope in @('Process','User','Machine')) {
    if ($null -ne [Environment]::GetEnvironmentVariable('PV_POSTGRES_DSN', $scope)) {
        throw "Clear PV_POSTGRES_DSN in $scope first; the services must use the DPAPI profile."
    }
}
foreach ($file in @('local_state\monitoring\postgres.active\connection.dpapi','local_state\monitoring\mqtt.yaml','frontend\dist\index.html')) {
    if (-not (Test-Path -LiteralPath "$root\$file" -PathType Leaf)) { throw "Missing: $file" }
}
if (Test-Path -LiteralPath "$root\local_state\monitoring\postgres.pending") { throw 'PostgreSQL cutover is pending.' }
if (-not $FFmpeg) { $FFmpeg = (Get-Command ffmpeg.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source }
if (-not $MediaMTX) {
    $MediaMTX = "$root\local_state\gateway\v1.22.1\mediamtx.exe"
    if (-not (Test-Path -LiteralPath $MediaMTX)) { $MediaMTX = (Get-Command mediamtx.exe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source }
}
$FFmpeg = (Resolve-Path -LiteralPath $FFmpeg).Path
$MediaMTX = (Resolve-Path -LiteralPath $MediaMTX).Path
if ((Split-Path -Leaf $FFmpeg) -ine 'ffmpeg.exe' -or -not (Test-Path -LiteralPath $FFmpeg -PathType Leaf) -or -not (Test-Path -LiteralPath $MediaMTX -PathType Leaf)) { throw 'Invalid FFmpeg or MediaMTX executable.' }
Push-Location -LiteralPath $root
try {
    @"
from pathlib import Path
from types import SimpleNamespace
import psycopg, yaml
from utils.node_dispatch import client_for, target
settings = yaml.safe_load(Path('local_state/monitoring/mqtt.yaml').read_text('utf-8'))
if (settings.get('enabled') is not True or settings.get('mode') != 'split'
        or settings.get('external_gateway') is not True):
    raise SystemExit('Use enabled: true, mode: split, external_gateway: true')
node = SimpleNamespace(destination=target(settings['site'], settings['node']))
for role in ('dashboard', 'worker'):
    client_for(node, settings, role)   # loads certificates, no connection
"@ | & $python -X utf8 -
    if ($LASTEXITCODE -ne 0) { throw 'Python/MQTT configuration or TLS preflight failed.' }
} finally { Pop-Location }
$logs = "$root\local_state\service_logs"
New-Item -Path $logs -ItemType Directory -Force | Out-Null
$path = "$(Split-Path -Parent $FFmpeg);%PATH%"
$created = @()
try {
    foreach ($def in $definitions) {
        $name = $def.Name
        Invoke-Nssm @('install', $name, $python)
        $created += $name
        Invoke-Nssm @('set', $name, 'Start', 'SERVICE_DISABLED')
        Invoke-Nssm @('set', $name, 'AppDirectory', $root)
        Invoke-Nssm @('set', $name, 'AppParameters', $def.Arguments)
        Invoke-Nssm @('set', $name, 'Description', 'PV monitoring; manually started after account setup')
        Invoke-Nssm @('set', $name, 'AppEnvironmentExtra', "PATH=$path", "PV_MEDIAMTX=$MediaMTX")
        Invoke-Nssm @('set', $name, 'AppStopMethodConsole', [string]$def.Grace)
        Invoke-Nssm @('set', $name, 'AppExit', 'Default', 'Restart')
        Invoke-Nssm @('set', $name, 'AppRestartDelay', '5000')
        Invoke-Nssm @('set', $name, 'AppStdout', "$logs\$name.stdout.log")
        Invoke-Nssm @('set', $name, 'AppStderr', "$logs\$name.stderr.log")
        Invoke-Nssm @('set', $name, 'AppRotateFiles', '1')
        Invoke-Nssm @('set', $name, 'AppRotateOnline', '1')
        Invoke-Nssm @('set', $name, 'AppRotateBytes', '10485760')
    }
} catch {
    foreach ($name in $created) { & $nssm remove $name confirm }
    throw
}
Write-Host "Registered but disabled. In services.msc set Log On to $($identity.Name) for the new services. Then rerun with -EnableManual (and the same -IncludeDingTalkImages selection)."
