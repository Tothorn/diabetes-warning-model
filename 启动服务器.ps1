Set-Location -Path $PSScriptRoot
Write-Host "启动中... 打开 http://127.0.0.1:5000   (Ctrl+C 停止)"
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\app\app.py"
