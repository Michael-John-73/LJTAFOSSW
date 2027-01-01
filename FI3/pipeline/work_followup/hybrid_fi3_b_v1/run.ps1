#requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('plan','lock','latents','decode','features','seal','predict','score','all')]
    [string]$Step,
    [string[]]$Captions,
    [string]$DataRoot = '.\assets',
    [switch]$ConfirmRun
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$host.UI.RawUI.WindowTitle = 'FI3 B | 45,000 pairs | CA2 / CUDA / confirmation'
if (($Step -ne 'plan') -and (-not $ConfirmRun)) {
    throw 'Use -ConfirmRun for lock, generation, prediction or evaluation.'
}
function Show-Fi3DeviceSnapshot {
    try {
        $smi = Get-Command -Name 'nvidia-smi.exe' -CommandType Application -ErrorAction Stop
        Write-Host '[GPU] device, utilization, VRAM used, VRAM total'
        & $smi.Source '-i' '0' '--query-gpu=name,utilization.gpu,memory.used,memory.total' '--format=csv,noheader'
    } catch {
        Write-Warning $_.Exception.Message
    }
}
$python = (Get-Command python -CommandType Application -ErrorAction Stop).Source
$entry = Join-Path $PSScriptRoot 'run.py'
$cmdArgs = @('-B','-u','-X','utf8',$entry,$Step.ToLowerInvariant(),'--data-root',$DataRoot)
if ($ConfirmRun) { $cmdArgs += '--confirm' }
if ($Captions) {
    $cmdArgs += '--captions'
    foreach ($file in $Captions) {
        $cmdArgs += (Resolve-Path -LiteralPath $file -ErrorAction Stop).ProviderPath
    }
}
$echoArgs = foreach ($item in $cmdArgs) { '"' + $item + '"' }
$timer = [Diagnostics.Stopwatch]::StartNew()
$rc = 1
Write-Host ('[START] {0} | FI3 | {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'),$Step)
Write-Host ('[COMMAND] & "{0}" {1}' -f $python,($echoArgs -join ' '))
try {
    Show-Fi3DeviceSnapshot
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Missing shared Python $python" }
    & $python @cmdArgs
    $rc = $LASTEXITCODE
} finally {
    $timer.Stop()
    Show-Fi3DeviceSnapshot
    Write-Host ('[END] {0} | elapsed {1} | exit code {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'),$timer.Elapsed,$rc)
}
exit $rc
