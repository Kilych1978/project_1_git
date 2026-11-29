@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist "coarse_features.py" (
    echo Распакуйте весь архив внутрь существующей папки программы как отдельную подпапку.
    echo Запускайте этот CMD из полученной подпапки помощника.
    pause
    exit /b 2
)
if not exist "regional_clock_proposal.py" (
    echo Не найден regional_clock_proposal.py. Распакуйте весь архив внутрь папки программы как отдельную подпапку.
    echo Запускайте этот CMD из полученной подпапки помощника.
    pause
    exit /b 2
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" analyze_source_clocks.py %*
    goto finished
)
if exist "..\.venv\Scripts\python.exe" (
    "..\.venv\Scripts\python.exe" analyze_source_clocks.py %*
    goto finished
)
where py >nul 2>nul
if not errorlevel 1 (
    py -3 analyze_source_clocks.py %*
    goto finished
)
where python >nul 2>nul
if not errorlevel 1 (
    python analyze_source_clocks.py %*
    goto finished
)
echo Python не найден. Используйте установленную папку аудиосинхронизатора.
pause
exit /b 2
:finished
set "source_clocks_exit=%errorlevel%"
if not "%source_clocks_exit%"=="0" echo Анализ остановлен. Прочитайте сообщение выше.
pause
exit /b %source_clocks_exit%
