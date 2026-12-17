@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Chua thay moi truong ao .venv! Hay cai dat moi truong truoc.
    pause
    exit /b 1
)
echo Dang khoi dong ViTone-VC (RVC v2 Real-time Tieng Viet)...
".venv\Scripts\python.exe" -m app.main %*
if errorlevel 1 pause
