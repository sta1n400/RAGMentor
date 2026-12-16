@echo off
cd /d "%~dp0"
python -X utf8 web_local.py
if errorlevel 1 pause
