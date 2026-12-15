<#
.SYNOPSIS
  Assistente de configuração do VisioVia (usuários, opções do .env, modelos).
.EXAMPLE
  .\scripts\configurar.ps1                # menu
  .\scripts\configurar.ps1 status
  .\scripts\configurar.ps1 usuarios
  .\scripts\configurar.ps1 set DEMO_ENABLED=false
#>
$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir  = if ($env:VENV_DIR) { $env:VENV_DIR } else { Join-Path $RepoRoot '.venv' }
$vpy = Join-Path $VenvDir 'Scripts\python.exe'
if (-not (Test-Path $vpy)) { throw "Ambiente não encontrado ($vpy). Rode antes: .\scripts\setup.ps1" }
$env:PYTHONUTF8 = '1'
& $vpy (Join-Path $RepoRoot 'scripts\configurar.py') @args
exit $LASTEXITCODE
