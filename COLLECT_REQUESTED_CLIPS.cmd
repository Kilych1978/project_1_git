@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0COLLECT_SOURCE_CLIPS.cmd" (
    echo Распакуйте этот сборщик в существующую папку программы рядом с COLLECT_SOURCE_CLIPS.cmd.
    pause
    exit /b 2
)
call "%~dp0COLLECT_SOURCE_CLIPS.cmd" 3:15 1:13:45 1:19:45
exit /b %errorlevel%
