@echo off
chcp 65001 > nul
cd /d %~dp0
echo [1/2] 필요한 패키지 설치 중...
python -m pip install -r requirements.txt
echo [2/2] 서비스 시작 - 브라우저에서 http://localhost:8501 이 열립니다. (종료: Ctrl+C)
python -m streamlit run app.py
pause
