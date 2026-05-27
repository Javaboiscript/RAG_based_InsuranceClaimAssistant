$script = Join-Path $PSScriptRoot 'verify_setup.py'
if (Get-Command python -ErrorAction SilentlyContinue) {
    python $script @args
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    py -3 $script @args
} else {
    Write-Error 'Python not found. Install Python or add it to PATH.'
    exit 1
}
