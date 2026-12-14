@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -u train.py --epochs 80 --batch-size 32
pause
