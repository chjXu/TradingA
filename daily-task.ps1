[CmdletBinding()]
param(
    [ValidateSet('Status','Install','Enable','Disable','Run','Remove')]
    [string]$Action = 'Status'
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$name = 'SockA-DailyResearch'
$root = $PSScriptRoot
$exe = Join-Path $root '.venv\Scripts\pythonw.exe'
$arguments = '-X utf8 -m quant.ui.daily_run --scheduled'
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

function Read-ResearchTask {
    Get-ScheduledTask -TaskPath '\' | Where-Object { $_.TaskName -eq $name }
}

$task = Read-ResearchTask
if ($task) {
    if ($task.Actions.Count -ne 1 -or $task.Actions[0].Execute -ne $exe -or
        $task.Actions[0].Arguments -ne $arguments -or $task.Actions[0].WorkingDirectory -ne $root) {
        throw "Another task uses $name. No changes made."
    }
}
if ($Action -eq 'Install' -and -not $task) {
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Missing project pythonw.exe' }
    if ((Get-TimeZone).Id -ne 'China Standard Time') { throw 'Set the local time zone to China Standard Time before installation.' }
    $job = New-ScheduledTaskAction -Execute $exe -Argument $arguments -WorkingDirectory $root
    $times = foreach ($time in @('17:30','20:30','08:15')) {
        New-ScheduledTaskTrigger -Weekly -WeeksInterval 1 -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $time
    }
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
    $options = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 15)
    Register-ScheduledTask -TaskName $name -TaskPath '\' -Action $job -Trigger $times -Settings $options -Principal $principal -Description 'Sock A local ETF simulation and research reports. No live trades.' | Out-Null
} elseif ($Action -notin @('Status','Install')) {
    if (-not $task) { throw 'Research task is not installed.' }
    switch ($Action) {
        'Enable'  { Enable-ScheduledTask -InputObject $task | Out-Null }
        'Disable' { Disable-ScheduledTask -InputObject $task | Out-Null }
        'Run'     { Start-ScheduledTask -InputObject $task }
        'Remove'  { Unregister-ScheduledTask -InputObject $task -Confirm }
    }
}
$task = Read-ResearchTask
if (-not $task) {
    [pscustomobject]@{name=$name; state='Absent'} | ConvertTo-Json -Compress
} else {
    $info = Get-ScheduledTaskInfo -TaskName $name -TaskPath '\'
    $nextTime = if ($info.NextRunTime) { $info.NextRunTime.ToString('yyyy-MM-dd HH:mm') }
    $lastTime = if ($info.LastRunTime.Year -gt 2000) { $info.LastRunTime.ToString('yyyy-MM-dd HH:mm') }
    [pscustomobject]@{
        name = $name
        state = [string]$task.State
        next = $nextTime
        last = $lastTime
        result = $info.LastTaskResult
        times = @($task.Triggers | ForEach-Object { ([datetime]$_.StartBoundary).ToString('HH:mm') })
    } | ConvertTo-Json -Compress
}
