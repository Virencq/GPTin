@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="setup" goto setup
if not exist ".venv\Scripts\python.exe" goto setup
goto run
:setup
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv || python -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto fail
choice /C YN /M "Install NVIDIA CUDA 12.8 PyTorch (N for CPU)"
if errorlevel 2 goto cpu
".venv\Scripts\python.exe" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 || goto fail
goto deps
:cpu
".venv\Scripts\python.exe" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu || goto fail
:deps
".venv\Scripts\python.exe" -m pip install -r requirements-olmoe.txt || goto fail
if /i "%~1"=="setup" exit /b 0
:run
".venv\Scripts\python.exe" -m scripts.pc %*
if errorlevel 1 goto fail
exit /b 0
:fail
echo GPTin could not finish. Check the error above. For a server crash check the fault log in your GPTin data folder.
if "%~1"=="" pause
exit /b 1
