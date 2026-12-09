@echo off
rem Sets up a virtual environment on Windows, runs the unit tests and the GUI test,
rem and writes the logs to evidence\windows\. Run it from the package folder.
setlocal
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -m venv .venv || goto :fail
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt pytest || goto :fail
if not exist evidence\windows mkdir evidence\windows
python -c "import platform,sys,tkinter;print(platform.platform());print(sys.version);print('Tk',tkinter.TkVersion)" > evidence\windows\environment.txt
set PYTHONPATH=src
python -m pytest -v > evidence\windows\unit_test_log.txt 2>&1
echo Unit tests exit code: %errorlevel%
python tests\run_gui_checks.py evidence\windows > evidence\windows\gui_test_console.txt 2>&1
echo GUI test exit code: %errorlevel%
echo Logs are in evidence\windows. To start the application: python src\main.py
exit /b 0
:fail
echo Setup failed. Install Python 3.11 or newer from python.org (tick "tcl/tk and IDLE").
exit /b 1
