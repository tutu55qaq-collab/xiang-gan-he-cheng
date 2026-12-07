@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 exit /b 1
set "MPLCONFIGDIR=%CD%\runs\.matplotlib"
if not "%~1"=="" goto cli
"runtime\python.exe" -X utf8 portable_menu.py
set "rc=%ERRORLEVEL%"
pause
goto end
:cli
"runtime\python.exe" -X utf8 spgd_9310_scintillation_index.py %*
set "rc=%ERRORLEVEL%"
:end
popd
exit /b %rc%
