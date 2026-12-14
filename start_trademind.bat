@echo off
cd /d "%~dp0"
echo Starting TradeMind AI Terminal on http://localhost:8501 ...
start "" http://localhost:8501
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8501
pause
