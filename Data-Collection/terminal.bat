@echo off
rem Het menu in de terminal (zonder desktop-app).
rem Zonder kleuren/animaties (bijv. voor een screenreader): terminal.bat --plain
cd /d "%~dp0"
title DUPLO Data-Collection (terminal)

if not exist ".venv\Scripts\python.exe" (
    echo Eerste keer: Python-omgeving installeren, dit duurt even...
    py -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install -q --upgrade pip
)
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt || goto :error

".venv\Scripts\python.exe" menu.py %*
pause
exit /b 0

:error
echo.
echo Installatie mislukt. Is Python geinstalleerd? Download via https://www.python.org
pause
exit /b 1
