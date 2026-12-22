# Launch PrepPilot Streamlit Frontend
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot
& "$ProjectRoot\.venv\Scripts\streamlit.exe" run frontend\app.py --server.port 8501
