param([int]$Port = 8787)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$bundledPython = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$pythonPath = if (Test-Path -LiteralPath $projectPython) { $projectPython } elseif (Test-Path -LiteralPath $bundledPython) { $bundledPython } else { (Get-Command python).Source }
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'dist\index.html'))) { throw '먼저 npm install 과 npm run build 를 실행해 주세요.' }
$localDependencies = Join-Path $PSScriptRoot '.server-deps'
if (-not (Test-Path -LiteralPath $projectPython) -and (Test-Path -LiteralPath $localDependencies)) { $env:PYTHONPATH = $localDependencies + [IO.Path]::PathSeparator + $env:PYTHONPATH }
Write-Host "FITSCENE: http://127.0.0.1:$Port" -ForegroundColor Green
& $pythonPath -m uvicorn server.app:app --host 127.0.0.1 --port $Port
