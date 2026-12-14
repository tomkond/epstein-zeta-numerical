@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHON=python"
python -c "import sys,sqlite3,lzma; sys.exit(sys.version_info[:2] < (3,10) or sys.maxsize < 2**32)" >nul 2>nul
if not errorlevel 1 goto found
set "PYTHON=py -3"
py -3 -c "import sys,sqlite3,lzma; sys.exit(sys.version_info[:2] < (3,10) or sys.maxsize < 2**32)" >nul 2>nul
if errorlevel 1 goto missing
:found
%PYTHON% -V
%PYTHON% -u run.py run --device NVIDIA --out results-RTX
set "status=%ERRORLEVEL%"
if not "%status%"=="0" goto done
echo.
echo Finished. Open results-RTX\paper for tables and figures.
goto done
:missing
echo Please install 64-bit Python 3.10 or later.
set "status=1"
:done
echo.
pause
popd
exit /b %status%
