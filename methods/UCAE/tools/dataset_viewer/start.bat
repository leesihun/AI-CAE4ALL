@echo off
chcp 65001 >nul
title dataset viewer
cd /d "%~dp0"
python server.py %*
if errorlevel 1 pause
