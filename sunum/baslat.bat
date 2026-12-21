@echo off
chcp 65001 >nul
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Python ortami bulunamadi: .venv klasoru yok. sunum\README.md dosyasina bakin.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" sunum\server.py
pause
