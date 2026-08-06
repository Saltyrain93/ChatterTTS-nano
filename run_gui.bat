@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
cd /d "%~dp0"
CALL venv\Scripts\activate.bat

echo ========================================================
echo KHOI DONG CHATTERBOX NANO SERVER
echo ========================================================
echo.
python run_gui.py
pause
