param([Parameter(Mandatory=$true)][string]$Python)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$action = New-ScheduledTaskAction -Execute $Python -Argument '-m scripts.pc scheduled' -WorkingDirectory $root
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$triggers = @(
    (New-ScheduledTaskTrigger -AtLogOn -User $user)
    (New-ScheduledTaskTrigger -Daily -At '02:00')
)
$options = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName 'GPTin Daily Learning' -Action $action -Trigger $triggers -Settings $options -Principal $principal -Force
