$ErrorActionPreference = 'Stop'
$name = 'PV-Monitor-Postgres-Daily'
$python = (Resolve-Path "$PSScriptRoot\.venv\Scripts\python.exe").Path
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$action = New-ScheduledTaskAction -Execute $python -Argument '-X utf8 -m utils.postgres_backup --daily' -WorkingDirectory $PSScriptRoot
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -RestartInterval (New-TimeSpan -Minutes 30) -RestartCount 3
$triggers = @((New-ScheduledTaskTrigger -Daily -At '02:00'), (New-ScheduledTaskTrigger -AtLogOn -User $user))
Register-ScheduledTask -TaskName $name -Action $action -Principal $principal -Trigger $triggers -Settings $settings -Description 'PV monitoring: verify or create daily PostgreSQL archive' | Select-Object TaskName,State
