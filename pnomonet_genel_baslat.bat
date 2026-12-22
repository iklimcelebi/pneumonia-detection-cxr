@echo off
chcp 65001 >nul
cd /d "%~dp0"
set MODEL=sunum\modeller\resnet50_genel.pth
if not exist "%MODEL%" (
  echo Model bulunamadi: %MODEL%
  pause
  exit /b 1
)
echo PnomoNet (cocuk + yetiskin modeli) basliyor. Bu pencereyi kapatmayin.
start "" /b cmd /c "timeout /t 12 /nobreak >nul & start http://127.0.0.1:8000"
.venv\Scripts\python.exe api.py --weights "%MODEL%" --data-dir sunum\ornekler
pause
