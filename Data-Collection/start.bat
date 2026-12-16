@echo off
rem Start de desktop-app zonder terminalvenster (via DUPLO.pyw).
rem Je kunt ook direct op DUPLO.pyw dubbelklikken.
rem Liever het menu in de terminal? Gebruik terminal.bat
cd /d "%~dp0"
where pyw >nul 2>nul && (start "" pyw "%~dp0DUPLO.pyw" & exit /b 0)
start "" "%~dp0DUPLO.pyw"
exit /b 0
