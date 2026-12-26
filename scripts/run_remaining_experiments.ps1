param(
    [string]$Project = "C:\Users\Yingchi Liu\Desktop\Tiny-DeepSeekMoE",
    [string]$Python = "D:\venvs\tiny-deepseekmoe\Scripts\python.exe",
    [string]$Artifacts = "D:\Tiny-DeepSeekMoE-artifacts",
    [int]$BatchSize = 8,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$runsDir = Join-Path $Artifacts "runs"
$dataDir = Join-Path $Artifacts "data"
$environment = Join-Path $Artifacts "environment.frozen.json"
$logDir = Join-Path $Artifacts "logs"
$rawSummaryDir = Join-Path $Artifacts "summary\raw"
$reportDir = Join-Path $Project "results\final"
$lockPath = Join-Path $Artifacts "remaining_experiments.lock"

$plan = @(
    [pscustomobject]@{ Id = "dense_s1337";       Group = "dense" }
    [pscustomobject]@{ Id = "dense_s2025";       Group = "dense" }
    [pscustomobject]@{ Id = "dense_s2026";       Group = "dense" }
    [pscustomobject]@{ Id = "standard_s1337";    Group = "standard_moe" }
    [pscustomobject]@{ Id = "standard_s2025";    Group = "standard_moe" }
    [pscustomobject]@{ Id = "standard_s2026";    Group = "standard_moe" }
    [pscustomobject]@{ Id = "fine_s1337";        Group = "fine_grained_only" }
    [pscustomobject]@{ Id = "fine_s2025";        Group = "fine_grained_only" }
    [pscustomobject]@{ Id = "fine_s2026";        Group = "fine_grained_only" }
    [pscustomobject]@{ Id = "full_s1337";        Group = "deepseekmoe_full" }
    [pscustomobject]@{ Id = "full_s2025";        Group = "deepseekmoe_full" }
    [pscustomobject]@{ Id = "full_s2026";        Group = "deepseekmoe_full" }
    [pscustomobject]@{ Id = "nobalance_s1337";   Group = "deepseekmoe_no_balance" }
    [pscustomobject]@{ Id = "nobalance_s2025";   Group = "deepseekmoe_no_balance" }
    [pscustomobject]@{ Id = "nobalance_s2026";   Group = "deepseekmoe_no_balance" }
)

function Assert-Success {
    param([int]$Code, [string]$Action)
    if ($Code -ne 0) {
        throw "$Action failed with exit code $Code"
    }
}

function Get-RunState {
    param([string]$ManifestPath)
    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
        return "missing"
    }
    $manifest = Get-Content -Raw -LiteralPath $ManifestPath | ConvertFrom-Json
    return [string]$manifest.run.status
}

$lockStream = $null
$transcriptStarted = $false

try {
    foreach ($required in @($Project, $Python, $Artifacts, $dataDir, $environment)) {
        if (-not (Test-Path -LiteralPath $required)) {
            throw "Required path not found: $required"
        }
    }
    foreach ($pair in @(
        @("train.bin", 80000000),
        @("validation_dev.bin", 2000000),
        @("validation_test.bin", 2000000)
    )) {
        $path = Join-Path $dataDir $pair[0]
        if (-not (Test-Path -LiteralPath $path) -or
            (Get-Item -LiteralPath $path).Length -ne $pair[1]) {
            throw "Unexpected or missing data stream: $path"
        }
    }

    $env:PYTHONUTF8 = "1"
    $env:PYTHONPATH = Join-Path $Project "src"
    $env:HF_HOME = "D:\hf-cache\tiny-deepseekmoe"
    Set-Location -LiteralPath $Project

    if (-not $DryRun) {
        New-Item -ItemType Directory -Force -Path $runsDir, $logDir, $rawSummaryDir | Out-Null
        try {
            $lockStream = [System.IO.File]::Open(
                $lockPath,
                [System.IO.FileMode]::OpenOrCreate,
                [System.IO.FileAccess]::ReadWrite,
                [System.IO.FileShare]::None
            )
        }
        catch {
            throw "Another experiment queue appears to be running. Lock: $lockPath"
        }

        $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $transcriptPath = Join-Path $logDir "remaining_$stamp.log"
        Start-Transcript -Path $transcriptPath -Append | Out-Null
        $transcriptStarted = $true
        Write-Host "Transcript: $transcriptPath"
        Write-Host "Validating tests and CUDA smoke before the queue starts..."

        & $Python -m pytest -q
        Assert-Success $LASTEXITCODE "pytest"

        & $Python -m tinymoe smoke-test --repo-root $Project --device cuda --seed 1337
        Assert-Success $LASTEXITCODE "CUDA smoke-test"
    }

    foreach ($item in $plan) {
        $runId = $item.Id
        $group = $item.Group
        $runDir = Join-Path $runsDir $runId
        $manifestPath = Join-Path $runDir "run_manifest.json"
        $state = Get-RunState $manifestPath
        Write-Host ""
        Write-Host "============================================================"
        Write-Host "[$runId] group=$group current_status=$state"
        Write-Host "============================================================"

        if ($state -eq "completed") {
            Write-Host "[$runId] already completed; training and final evaluation will be skipped."
        }
        elseif ($DryRun) {
            if ($state -eq "missing") {
                Write-Host "[$runId] would train from scratch."
            }
            elseif ($state -in @("running", "stopped", "failed")) {
                Write-Host "[$runId] would resume latest.pt."
            }
            elseif ($state -eq "trained") {
                Write-Host "[$runId] would skip training and run evaluation."
            }
            else {
                throw "Unsupported status for ${runId}: $state"
            }
            continue
        }
        else {
            if ($state -eq "missing") {
                if (Test-Path -LiteralPath $runDir) {
                    $existing = @(Get-ChildItem -Force -LiteralPath $runDir)
                    if ($existing.Count -gt 0) {
                        throw "Run directory exists without a manifest and is not empty: $runDir"
                    }
                    Remove-Item -LiteralPath $runDir
                }
                Write-Host "[$runId] starting formal training."
                & $Python -m tinymoe train `
                    --run-id $runId `
                    --matrix configs/experiment_matrix.csv `
                    --output-dir $runsDir `
                    --train-bin (Join-Path $dataDir "train.bin") `
                    --dev-bin (Join-Path $dataDir "validation_dev.bin") `
                    --test-bin (Join-Path $dataDir "validation_test.bin") `
                    --dataset-version "roneneldan/TinyStories;datasets==4.8.5;prepared=2026-12-25" `
                    --tokenizer-version "gpt2;tiktoken==0.14.0" `
                    --environment $environment `
                    --decision "D-005,D-006" `
                    --monitor-start 0
                Assert-Success $LASTEXITCODE "training $runId"
            }
            elseif ($state -in @("running", "stopped", "failed")) {
                $latest = Join-Path $runDir "latest.pt"
                if (-not (Test-Path -LiteralPath $latest -PathType Leaf)) {
                    throw "Run $runId is $state but latest.pt is missing; manual inspection is required."
                }
                Write-Host "[$runId] resuming from latest.pt."
                & $Python -m tinymoe train `
                    --run-id $runId `
                    --matrix configs/experiment_matrix.csv `
                    --output-dir $runsDir `
                    --train-bin (Join-Path $dataDir "train.bin") `
                    --dev-bin (Join-Path $dataDir "validation_dev.bin") `
                    --test-bin (Join-Path $dataDir "validation_test.bin") `
                    --dataset-version "roneneldan/TinyStories;datasets==4.8.5;prepared=2026-12-25" `
                    --tokenizer-version "gpt2;tiktoken==0.14.0" `
                    --environment $environment `
                    --decision "D-005,D-006" `
                    --monitor-start 0 `
                    --resume
                Assert-Success $LASTEXITCODE "resuming $runId"
            }
            elseif ($state -eq "trained") {
                Write-Host "[$runId] training is already recorded; continuing with evaluation."
            }
            else {
                throw "Unsupported status for ${runId}: $state"
            }
        }

        if (-not $DryRun) {
            $manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
            if ([string]$manifest.run.status -ne "completed") {
                Write-Host "[$runId] evaluating final.pt on validation_dev and validation_test."
                & $Python -m tinymoe evaluate `
                    $manifestPath `
                    --repo-root $Project `
                    --device cuda `
                    --data-dir $dataDir `
                    --batch-size $BatchSize
                Assert-Success $LASTEXITCODE "evaluation $runId"
                $manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
            }

            if ($group -in @("standard_moe", "deepseekmoe_full")) {
                $probeRelative = [string]$manifest.artifacts.redundancy_probe_csv
                $probeExists = $probeRelative -and
                    (Test-Path -LiteralPath (Join-Path $runDir $probeRelative) -PathType Leaf)
                if (-not $probeExists) {
                    Write-Host "[$runId] running frozen-model masking probe on validation_test."
                    & $Python -m tinymoe probe `
                        $manifestPath `
                        --repo-root $Project `
                        --device cuda `
                        --data-dir $dataDir `
                        --split validation_test `
                        --batch-size $BatchSize
                    Assert-Success $LASTEXITCODE "probe $runId"
                }
            }

            Write-Host "[$runId] verifying manifest and artifacts."
            $verifyOutput = & $Python -m tinymoe verify-run `
                $manifestPath `
                --matrix (Join-Path $Project "configs\experiment_matrix.csv") 2>&1
            if ($LASTEXITCODE -ne 0) {
                $verifyOutput | ForEach-Object { Write-Host $_ }
                throw "verification failed for $runId"
            }
            $manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
            if ([string]$manifest.run.status -ne "completed" -or
                -not [bool]$manifest.outcome.completed_as_planned) {
                throw "Manifest for $runId is not completed_as_planned after evaluation."
            }
            Write-Host "[$runId] verified."
        }
        elseif ($group -in @("standard_moe", "deepseekmoe_full")) {
            Write-Host "[$runId] would run the masking probe after evaluation."
        }
    }

    if ($DryRun) {
        Write-Host ""
        Write-Host "Dry run finished. No files or GPU jobs were changed."
        return
    }

    Write-Host ""
    Write-Host "All 15 runs are complete. Aggregating results..."
    $mainRows = [System.Collections.Generic.List[object]]::new()
    $routingRows = [System.Collections.Generic.List[object]]::new()
    $probeRows = [System.Collections.Generic.List[object]]::new()
    $trainingRows = [System.Collections.Generic.List[object]]::new()

    foreach ($item in $plan) {
        $runId = $item.Id
        $runDir = Join-Path $runsDir $runId
        $manifest = Get-Content -Raw -LiteralPath (Join-Path $runDir "run_manifest.json") |
            ConvertFrom-Json
        if ([string]$manifest.run.status -ne "completed") {
            throw "Cannot aggregate: $runId is not completed."
        }
        foreach ($row in (Import-Csv -LiteralPath (Join-Path $runDir $manifest.artifacts.main_result_row))) {
            $mainRows.Add($row)
        }
        foreach ($row in (Import-Csv -LiteralPath (Join-Path $runDir $manifest.artifacts.training_metrics_csv))) {
            $trainingRows.Add($row)
        }
        if ($manifest.artifacts.routing_metrics_csv) {
            foreach ($row in (Import-Csv -LiteralPath (Join-Path $runDir $manifest.artifacts.routing_metrics_csv))) {
                $routingRows.Add($row)
            }
        }
        if ($manifest.artifacts.redundancy_probe_csv) {
            foreach ($row in (Import-Csv -LiteralPath (Join-Path $runDir $manifest.artifacts.redundancy_probe_csv))) {
                $probeRows.Add($row)
            }
        }
    }
    if ($mainRows.Count -ne 15 -or $routingRows.Count -eq 0 -or $probeRows.Count -eq 0) {
        throw "Aggregated result tables are incomplete."
    }

    $mainRows | Export-Csv -LiteralPath (Join-Path $rawSummaryDir "main_results.csv") -NoTypeInformation -Encoding utf8
    $routingRows | Export-Csv -LiteralPath (Join-Path $rawSummaryDir "routing_metrics.csv") -NoTypeInformation -Encoding utf8
    $probeRows | Export-Csv -LiteralPath (Join-Path $rawSummaryDir "redundancy_probe.csv") -NoTypeInformation -Encoding utf8
    $trainingRows | Export-Csv -LiteralPath (Join-Path $rawSummaryDir "training_metrics.csv") -NoTypeInformation -Encoding utf8
    New-Item -ItemType Directory -Force -Path $reportDir | Out-Null

    & $Python -m tinymoe report `
        --per-seed (Join-Path $rawSummaryDir "main_results.csv") `
        --routing (Join-Path $rawSummaryDir "routing_metrics.csv") `
        --probe (Join-Path $rawSummaryDir "redundancy_probe.csv") `
        --training-metrics (Join-Path $rawSummaryDir "training_metrics.csv") `
        --output-dir $reportDir
    Assert-Success $LASTEXITCODE "final report"
    Write-Host ""
    Write-Host "ALL DONE."
    Write-Host "Reports: $reportDir"
    Write-Host "Raw checkpoints and logs: $runsDir"
}
finally {
    if ($transcriptStarted) {
        Stop-Transcript | Out-Null
    }
    if ($null -ne $lockStream) {
        $lockStream.Dispose()
    }
}
