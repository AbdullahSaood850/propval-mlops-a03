# Reset the model registry to the Ridge Champion v1.0.0 so DAG 1's promotion
# path can be demonstrated again from a clean state (e.g. for fresh report
# screenshots). Data CSVs are kept; Airflow run history is not touched.
#
#   .\scripts\reset_baseline.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

foreach ($dir in "artifacts/champion", "artifacts/archive", "artifacts/runs", "artifacts/reports") {
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
}

$py = if (Test-Path ".venv/Scripts/python.exe") { ".venv/Scripts/python.exe" } else { "python" }
& $py include/ml/train.py --data-path data/baseline_train.csv --model-name ridge --output-path artifacts/champion/model.joblib
& $py include/ml/evaluate.py --model-path artifacts/champion/model.joblib --eval-path data/eval_holdout.csv `
    --metrics-path artifacts/champion/metrics.json --model-version 1.0.0 --model-family Ridge
Write-Host "Champion reset to Ridge v1.0.0." -ForegroundColor Green
