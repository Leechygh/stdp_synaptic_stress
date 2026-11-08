<##
.SYNOPSIS
Run inference-only adaptive threshold sweeps on an existing synaptic_stress checkpoint.
.EXAMPLE
.\scripts\run_theta_sweep.ps1 -Checkpoint "results\diehl_cook_10k_theta_plus_010\01_mnist" -DataDir "datasets"
.NOTES
Run from the repository root. Does not retrain or overwrite the checkpoint.
Output directories must not already contain results.
##>
param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [string]$DataDir = "",
    [string]$OutputRoot = "",
    [string]$Python = "python",
    [string]$Device = "auto",
    [int]$Threads = 2
)

$ErrorActionPreference = "Stop"
if ($Threads -lt 1) { throw "Threads must be >= 1" }

$checkpointItem = Get-Item -LiteralPath $Checkpoint -ErrorAction Stop
if ($checkpointItem.PSIsContainer) {
    $stagePath = $checkpointItem.FullName
} else {
    $stagePath = $checkpointItem.DirectoryName
}
if (-not $OutputRoot) {
    $OutputRoot = Join-Path $stagePath "theta_sweep"
}
New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
$root = (Resolve-Path -LiteralPath $OutputRoot).Path

$scales = @("0.5", "0.25", "0.1", "0.0")
$summary = @()
foreach ($theta in $scales) {
    $tag = $theta.Replace(".", "p")
    $folder = Join-Path $root "theta_$tag"
    if ((Test-Path -LiteralPath $folder) -and @(Get-ChildItem -LiteralPath $folder -Force).Count -gt 0) {
        throw "Output already contains files: $folder. Choose a new -OutputRoot or remove that folder manually."
    }
    Write-Host "`n=== Evaluating theta scale $theta ===" -ForegroundColor Cyan
    $cmdArgs = @(
        "-m", "synaptic_stress", "evaluate-readouts",
        "--checkpoint", $checkpointItem.FullName,
        "--theta-scale", $theta,
        "--rebuild-assignment",
        "--output-dir", $folder,
        "--device", $Device,
        "--threads", "$Threads"
    )
    if ($DataDir) { $cmdArgs += @("--data-dir", $DataDir) }
    & $Python @cmdArgs
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed at theta scale $theta (exit $LASTEXITCODE)" }

    $metrics = Get-Content -LiteralPath (Join-Path $folder "metrics.json") -Raw | ConvertFrom-Json
    $rows = @(Import-Csv -LiteralPath (Join-Path $folder "predictions.csv"))
    $avgSpikes = ($rows | Measure-Object -Property spikes -Average).Average
    $avgActive = ($rows | Measure-Object -Property active_neurons -Average).Average
    $summary += [PSCustomObject]@{
        Theta = $theta
        Silent = [int]$metrics.silent_samples
        SilentPercent = [math]::Round(100.0 * $metrics.silent_samples / [math]::Max($rows.Count, 1), 2)
        MeanSpikes = [math]::Round($avgSpikes, 2)
        MeanActive = [math]::Round($avgActive, 2)
        Soft1GramPercent = [math]::Round(100.0 * $metrics.soft_1gram.accuracy_counting_no_decision_as_wrong, 2)
        Soft2GramPercent = [math]::Round(100.0 * $metrics.soft_2gram.accuracy_counting_no_decision_as_wrong, 2)
        NoVote2Gram = [int]$metrics.soft_2gram.no_vote_samples
    }
}
Write-Host "`n=== Theta sweep summary ===" -ForegroundColor Green
$summary | Format-Table -AutoSize
$csvPath = Join-Path $root "summary.csv"
$summary | Export-Csv -LiteralPath $csvPath -NoTypeInformation -Encoding UTF8
Write-Host "Saved summary: $csvPath"
