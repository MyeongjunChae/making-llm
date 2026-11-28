# Runs every correctness check in the repo.  Exit code 0 means all green.
#
#   powershell -ExecutionPolicy Bypass -File tests\run_checks.ps1
#
# The gradient checks are the important ones: they compare the analytic
# backward pass against central finite differences.  If they pass, the
# training loop is differentiating the model that is actually in front of it.

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe  = Join-Path $root 'build\llm.exe'
if (-not (Test-Path $exe)) { $exe = Join-Path $root 'build\llm_dev.exe' }
if (-not (Test-Path $exe)) { throw "build the project first (build.bat)" }

$fail = 0
function Step($name, $block) {
    Write-Host ""
    Write-Host "=== $name ===" -ForegroundColor Cyan
    & $block
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $name" -ForegroundColor Red
        $script:fail++
    }
}

Step 'layernorm kernel' {
    & $exe lncheck
}

Step 'attention kernel' {
    & $exe attncheck
}

# A spread of shapes: single position, single head, several heads, and the
# real 1.26M configuration.  Both attention variants.
$shapes = @(
    @(1, 1, 8,   1, 2),
    @(1, 1, 8,   4, 2),
    @(2, 2, 16,  8, 2),
    @(2, 4, 16,  8, 3),
    @(3, 4, 32, 16, 2),
    @(4, 8, 128, 64, 4)
)
foreach ($s in $shapes) {
    $l, $h, $e, $c, $b = $s
    foreach ($wo in @($false, $true)) {
        $label = "gradcheck L=$l H=$h C=$e T=$c B=$b wo=$wo"
        Step $label {
            $args = @('gradcheck', '--layers', $l, '--heads', $h, '--emb', $e,
                      '--ctx', $c, '--batch', $b)
            if ($wo) { $args += '--use-wo' }
            & $exe @args
        }
    }
}

$merges = Join-Path $root 'data\tinyshakespeare.merges.bin'
$corpus = Join-Path $root 'data\tinyshakespeare.txt'
if ((Test-Path $merges) -and (Test-Path $corpus)) {
    Step 'tokenizer round trip' {
        & $exe roundtrip --merges $merges --data $corpus
    }
} else {
    Write-Host ""
    Write-Host "skipping tokenizer round trip (run scripts\download_data.ps1 and 'llm bpe' first)" -ForegroundColor Yellow
}

Write-Host ""
if ($fail -eq 0) {
    Write-Host "ALL CHECKS PASSED" -ForegroundColor Green
    exit 0
} else {
    Write-Host "$fail CHECK GROUP(S) FAILED" -ForegroundColor Red
    exit 1
}
