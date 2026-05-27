@echo off
setlocal
set "SCRIPT=%~dp0verify_setup.py"
where python >nul 2>&1
if %ERRORLEVEL%==0 (
    python "%SCRIPT%" %*
) else (
    py -3 "%SCRIPT%" %*
)
endlocal
