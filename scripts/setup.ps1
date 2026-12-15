<#
.SYNOPSIS
  Instalação do VisioVia Intelligence no Windows (PowerShell 5.1 ou 7+).

.DESCRIPTION
  Cria o ambiente virtual .venv, instala as dependências, copia o .env.example para .env
  e baixa os modelos ONNX para models_local\.

  Se o Windows bloquear o script, rode uma vez nesta janela:
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

.EXAMPLE
  .\scripts\setup.ps1
  .\scripts\setup.ps1 -Dev          # também pytest, ruff e pre-commit
  .\scripts\setup.ps1 -NoModels
  .\scripts\setup.ps1 -NoConfig     # não abre a configuração inicial (administrador e opções) no fim
#>
[CmdletBinding()]
param(
  [switch]$Dev,
  [switch]$NoModels,
  [switch]$NoConfig
)
$ErrorActionPreference = 'Stop'

$RepoRoot   = Split-Path -Parent $PSScriptRoot
$ServiceDir = Join-Path $RepoRoot 'vision-platform\services\inference-service'
$VenvDir    = if ($env:VENV_DIR) { $env:VENV_DIR } else { Join-Path $RepoRoot '.venv' }

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Warn($msg) { Write-Warning $msg }

Step 'Python'
# Cada candidato é "comando [argumentos]". O "python" da Microsoft Store (atalho sem Python) falha no teste e é pulado.
$py = $null
foreach ($cand in @('py -3.12', 'py -3.11', 'py -3.10', 'python', 'python3')) {
  $parts = @($cand -split ' ')
  if (-not (Get-Command $parts[0] -ErrorAction SilentlyContinue)) { continue }
  $cargs = @($parts | Select-Object -Skip 1)
  $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'   # o stderr do "py" não pode virar exceção
  try {
    & $parts[0] @cargs -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' 2>$null | Out-Null
    $ok = ($LASTEXITCODE -eq 0)
  } catch { $ok = $false } finally { $ErrorActionPreference = $prev }
  if ($ok) { $py = $parts; break }
}
if (-not $py) {
  throw 'Python 3.10 a 3.12 não encontrado (3.13 ou mais novo ainda não funciona). Instale o 3.12: winget install Python.Python.3.12 (ou em https://www.python.org/downloads/ marcando "Add python.exe to PATH") e abra um novo PowerShell.'
}
$pyExe = $py[0]; $pyArgs = @($py | Select-Object -Skip 1)
& $pyExe @pyArgs -V

Step "Ambiente virtual ($VenvDir)"
$vpy = Join-Path $VenvDir 'Scripts\python.exe'
if (-not (Test-Path $vpy)) { & $pyExe @pyArgs -m venv $VenvDir; if ($LASTEXITCODE) { throw 'Falha ao criar o ambiente virtual.' } }
& $vpy -m pip install --upgrade pip --quiet

Step 'Dependências'
& $vpy -m pip install -r (Join-Path $ServiceDir 'requirements.txt')
if ($LASTEXITCODE) { throw 'Falha ao instalar as dependências.' }
if ($Dev) {
  & $vpy -m pip install -r (Join-Path $ServiceDir 'requirements-dev.txt')
  if (Test-Path (Join-Path $RepoRoot '.git')) { & (Join-Path $VenvDir 'Scripts\pre-commit.exe') install }
}

Step 'Configuração (.env)'
$envFile = Join-Path $ServiceDir '.env'
if (Test-Path $envFile) {
  Write-Host "Mantido: $envFile já existe."
} else {
  Copy-Item (Join-Path $ServiceDir '.env.example') $envFile
  Write-Host "Criado: $envFile (a partir do .env.example)"
  # Só o usuário atual lê e grava (o .env pode receber senhas de câmera). Se falhar, segue com a permissão da pasta.
  $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
  try { & icacls $envFile /inheritance:r /grant:r "$($env:USERNAME):(R,W)" 2>$null | Out-Null } catch { } finally { $ErrorActionPreference = $prev }
}

if (-not $NoModels) {
  Step 'Modelos ONNX (models_local\)'
  & $vpy (Join-Path $RepoRoot 'scripts\download_models.py')
  if ($LASTEXITCODE) { Warn 'Faltou algum modelo obrigatório (veja acima).' }
}

Step 'FFmpeg (só para câmera RTSP em segundo plano)'
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
  Write-Host 'ok: ffmpeg encontrado'
} else {
  Warn 'ffmpeg não encontrado. Painel, fotos e vídeos funcionam sem ele; para RTSP: winget install Gyan.FFmpeg'
}

# Configuração inicial (administrador e opções) só num console interativo; na CI e com entrada redirecionada, pula.
if (-not $NoConfig -and -not $env:CI -and [Environment]::UserInteractive -and -not [Console]::IsInputRedirected -and -not [Console]::IsOutputRedirected) {
  Step 'Configuração inicial'
  $env:PYTHONUTF8 = '1'
  & $vpy (Join-Path $RepoRoot 'scripts\configurar.py') primeira-vez
  if ($LASTEXITCODE) { Warn 'Configuração inicial não terminou; rode .\scripts\configurar.ps1 depois.' }
}

Step 'Pronto'
Write-Host 'Para iniciar:   .\start.ps1'
Write-Host 'Depois abra:    http://127.0.0.1:8000   (sem administrador? .\scripts\configurar.ps1 primeira-vez)'
Write-Host 'Configurar:     .\scripts\configurar.ps1   (usuários, opções do .env, modelos, situação)'
Write-Host '                numa janela nova, antes: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force'
Write-Host "Testes:         .\scripts\setup.ps1 -Dev ; & '$vpy' -m pytest"
Write-Host "Configuração:   $envFile"
