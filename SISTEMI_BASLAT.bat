@echo off
title DermAI - Baslatici
set "ROOT=%~dp0"

if not exist "%ROOT%.venv\Scripts\python.exe" (
    echo Once 1_KURULUM.bat dosyasini calistirin.
    pause
    exit /b 1
)

REM Terminale sakal orani vb. bilgileri yazdirir ve debug_mask.png kaydeder. Gerek kalmayinca satiri silin.
set DERMAI_DEBUG=1

echo Python AI servisi baslatiliyor (port 8000)...
start "DermAI - Python AI" /D "%ROOT%ai_service" cmd /k ""%ROOT%.venv\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000"

where mvn >nul 2>nul
if not %errorlevel%==0 goto :no_maven

echo Spring Boot baslatiliyor (port 8080)... Ilk acilis 1-2 dakika surebilir.
start "DermAI - Spring Boot" /D "%ROOT%backend" cmd /k "mvn spring-boot:run"
timeout /t 40 >nul
start http://localhost:8080
exit /b 0

:no_maven
echo Maven bulunamadi: sadece Python servisi ile aciliyor.
echo Spring Boot ve veritabani kaydi icin JDK 17 veya 21 ile Maven kurun.
timeout /t 5 >nul
start http://localhost:8000