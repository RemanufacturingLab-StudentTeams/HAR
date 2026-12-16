@echo off
rem Alias voor scripts\run_compare_models.bat: taakbewust benchmarkrapport.
rem Gebruik bijvoorbeeld: scripts\run_benchmark.bat --task action_classification
call "%~dp0run_compare_models.bat" %*
exit /b %ERRORLEVEL%
