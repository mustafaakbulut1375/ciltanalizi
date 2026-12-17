@echo off
title DermAI - Kurulum
echo ========================================================
echo  DermAI Kurulum: Python sanal ortami ve kutuphaneler
echo ========================================================
cd /d "%~dp0"

set "PY=python"
where py >nul 2>nul
if %errorlevel%==0 set "PY=py -3"

%PY% --version
if errorlevel 1 (
    echo.
    echo HATA: Python bulunamadi. https://www.python.org/downloads/ adresinden Python 3.10-3.12 kurun.
    echo Kurulumda "Add Python to PATH" kutusunu isaretlemeyi unutmayin.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Sanal ortam olusturuluyor...
    %PY% -m venv .venv
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r ai_service\requirements.txt
if errorlevel 1 (
    echo HATA: Kutuphaneler kurulamadi. Internet baglantinizi kontrol edin.
    pause
    exit /b 1
)

echo.
echo Hizli test calistiriliyor...
cd ai_service
"..\.venv\Scripts\python.exe" test_local.py
echo.
echo Kurulum tamam. Simdi SISTEMI_BASLAT.bat dosyasini calistirin.
pause
