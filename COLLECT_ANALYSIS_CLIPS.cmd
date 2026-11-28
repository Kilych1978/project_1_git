@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist "coarse_features.py" (
    echo Распакуйте сборщик в существующую папку программы рядом со start_sync.py.
    pause
    exit /b 2
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" collect_analysis_clips.py %*
    goto finished
)
where py >nul 2>nul
if not errorlevel 1 (
    py -3 collect_analysis_clips.py %*
    goto finished
)
where python >nul 2>nul
if not errorlevel 1 (
    python collect_analysis_clips.py %*
    goto finished
)
echo Python не найден. Используйте установленную папку аудиосинхронизатора.
pause
exit /b 2
:finished
set "analysis_clips_exit=%errorlevel%"
if not "%analysis_clips_exit%"=="0" echo Сбор остановлен. Прочитайте сообщение выше.
pause
exit /b %analysis_clips_exit%
