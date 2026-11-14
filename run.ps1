$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Create .venv and install the project first; see README.md.' }
& $pythonExe -m patient_line_lab.cli @args
exit $LASTEXITCODE
