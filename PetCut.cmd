@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PETCUT_EXE="
for %%F in ("auto_worker.py" "app\petcut_app\main.py" "weights\mobile_sam.pt" "weights\locator.ts" "runs\multi\best.pt") do (
    if not exist "%%~F" (
        echo Missing %%~F. Keep PetCut.cmd in the complete PetCut folder.
        goto :failed
    )
)
call :probe ".venv\Scripts\python.exe"
call :probe "venv\Scripts\python.exe"
if defined VIRTUAL_ENV call :probe "%VIRTUAL_ENV%\Scripts\python.exe"
if defined CONDA_PREFIX call :probe "%CONDA_PREFIX%\python.exe"
if defined PETCUT_EXE goto :launch
for /f "delims=" %%P in ('where python.exe 2^>nul') do call :probe "%%P"
if defined PETCUT_EXE goto :launch
if exist "%USERPROFILE%\.conda\environments.txt" (
    for /f "usebackq delims=" %%D in ("%USERPROFILE%\.conda\environments.txt") do call :probe "%%D\python.exe"
)
if defined PETCUT_EXE goto :launch
for /f "delims=" %%P in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do call :probe "%%P"
if not defined PETCUT_EXE (
    echo No compatible Python environment found. See README.md for setup.
    echo Install requirements-runtime.txt and app\requirements.txt in the same environment.
    goto :failed
)

:launch
if /i "%~1"=="--check" (
    echo PetCut ready: "%PETCUT_EXE%"
) else (
    start "" "%PETCUT_EXE%" -m app.petcut_app.main --backend auto_worker.py --decoder runs/multi/best.pt
)
popd
exit /b 0

:probe
if defined PETCUT_EXE exit /b
if not exist "%~1" exit /b
if not exist "%~dp1pythonw.exe" exit /b
if /i "%~dp1"=="%LOCALAPPDATA%\Microsoft\WindowsApps\" exit /b
"%~1" -c "import sys, importlib.util as u; sys.exit(not (sys.version_info >= (3,10) and all(u.find_spec(n) for n in ('PySide6','numpy','PIL','cv2','torch','torchvision','timm'))))" >nul 2>&1
if not errorlevel 1 set "PETCUT_EXE=%~dp1pythonw.exe"
exit /b

:failed
if /i not "%~1"=="--check" pause
popd
exit /b 1
