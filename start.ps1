<#
.SYNOPSIS
  Inicia o VisioVia Intelligence no Windows (equivalente ao ./start.sh no modo painel).

.DESCRIPTION
  Sobe a API e o painel em http://127.0.0.1:8000. Sem câmera RTSP em segundo plano: fotos,
  vídeos enviados, vídeos gravados e câmeras ao vivo pelo painel funcionam normalmente.
  Encerre com Ctrl+C. As demais configurações vêm do
  vision-platform\services\inference-service\.env.

.EXAMPLE
  .\start.ps1
  .\start.ps1 -Port 8080
  .\start.ps1 -BindHost 0.0.0.0     # aceita acessos de outras máquinas da rede
  .\start.ps1 -Reload               # recarrega ao salvar o código (desenvolvimento)
#>
[CmdletBinding()]
param(
  [int]$Port = 8000,
  [string]$BindHost = '127.0.0.1',
  [switch]$Reload
)
$ErrorActionPreference = 'Stop'

$RepoRoot   = $PSScriptRoot
$ServiceDir = Join-Path $RepoRoot 'vision-platform\services\inference-service'
$vpy = if ($env:VENV_PY) { $env:VENV_PY } else { Join-Path $RepoRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path $vpy)) { throw "Ambiente não encontrado ($vpy). Rode antes: .\scripts\setup.ps1" }

# Como o ./start.sh: estes padrões valem quando a variável não está definida no ambiente
# (para trocar, defina antes: $env:SQLITE_PATH = 'D:\dados\visiovia.db'). O resto vem do .env.
function Set-Default($name, $value) {
  if (-not [Environment]::GetEnvironmentVariable($name)) {
    [Environment]::SetEnvironmentVariable($name, $value, 'Process')
  }
}

$dataRoot = if ($env:VISIOVIA_DATA_DIR) { $env:VISIOVIA_DATA_DIR } else { Join-Path $env:LOCALAPPDATA 'VisioVia' }
Set-Default 'ENABLE_BACKGROUND_PIPELINE' 'false'
Set-Default 'ALLOW_SYNTHETIC_DEMO' 'false'
Set-Default 'RTSP_URL' 'disabled://no-camera'
Set-Default 'SAVE_FRAMES' 'true'
Set-Default 'SQLITE_PATH' (Join-Path $dataRoot 'visiovia.db')
Set-Default 'FRAMES_DIR' (Join-Path $dataRoot 'frames')
$env:PYTHONPATH = $ServiceDir

$dirs = @()
if ($env:SQLITE_PATH) { $dirs += Split-Path -Parent $env:SQLITE_PATH }
if ($env:FRAMES_DIR)  { $dirs += $env:FRAMES_DIR }
foreach ($d in $dirs) {
  if ($d -and -not (Test-Path $d)) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
}

Write-Host '============================================================'
Write-Host 'VisioVia Intelligence'
Write-Host "Python : $vpy"
Write-Host "URL    : http://${BindHost}:$Port   (API: /docs)"
Write-Host "Dados  : $env:SQLITE_PATH"
Write-Host '============================================================'

Push-Location $ServiceDir
try {
  $uv = @('-m', 'uvicorn', 'main:app', '--host', $BindHost, '--port', "$Port")
  if ($Reload) { $uv += '--reload' }
  & $vpy @uv
} finally {
  Pop-Location
}
