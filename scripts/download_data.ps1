# Downloads tinyshakespeare (1,115,394 bytes) into data/.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$out  = Join-Path $root 'data\tinyshakespeare.txt'

if (Test-Path $out) {
    Write-Host "already present: $out"
    exit 0
}

$url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
Write-Host "downloading $url"
curl.exe -sL $url -o $out

$len = (Get-Item $out).Length
Write-Host "wrote $out ($len bytes)"
