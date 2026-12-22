# Launch PrepPilot FastAPI Backend
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot
& "$ProjectRoot\.venv\Scripts\uvicorn.exe" preppilot.api.main:app --host 127.0.0.1 --port 8000 --reload
