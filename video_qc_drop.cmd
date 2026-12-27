@echo off
setlocal DisableDelayedExpansion
if "%~1"=="" goto usage
if not exist "%~dp0video_qc.cmd" goto missing
if not exist "%~dp0video_qc.py" goto missing

rem Defer both expansions until CALL parses the command to keep literal file names.
call "%%~dp0video_qc.cmd" %%*
set "result=%errorlevel%"
goto finish

:missing
echo Keep both launchers next to video_qc.py or create a shortcut instead.
set "result=2"
goto finish

:usage
echo Drag one or more video files onto video_qc_drop.cmd.
set "result=2"

:finish
echo(
echo Exit code %result%
pause
exit /b %result%
