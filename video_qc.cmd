@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
if "%~1"=="" goto usage

if defined VIDEO_QC_PYTHON if exist "%VIDEO_QC_PYTHON%" goto configured

where py >nul 2>&1
if errorlevel 1 goto check_python
py -3 -B -c "import numpy, PIL" >nul 2>&1
if errorlevel 1 goto check_python
py -3 -B -X utf8 "%~dp0video_qc.py" %*
exit /b %errorlevel%

:check_python
where python >nul 2>&1
if errorlevel 1 goto missing_python
python -B -c "import numpy, PIL" >nul 2>&1
if errorlevel 1 goto missing_python
python -B -X utf8 "%~dp0video_qc.py" %*
exit /b %errorlevel%

:configured
"%VIDEO_QC_PYTHON%" -B -X utf8 "%~dp0video_qc.py" %*
exit /b %errorlevel%

:missing_python
echo Python 3.10+ with numpy and Pillow was not found. 1>&2
echo Install dependencies with: pip install -r "%~dp0requirements.txt" 1>&2
echo Or set VIDEO_QC_PYTHON to a Python executable that has numpy and Pillow installed. 1>&2
exit /b 2

:usage
echo Drag one or more video files onto video_qc.cmd, or run:
echo   video_qc.cmd VIDEO [VIDEO ...] [--allow-no-audio] [OPTIONS]
exit /b 2
