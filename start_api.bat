@echo off
cd /d "C:\Users\Lenovo\Downloads\Time Series"
call .venv\Scripts\activate.bat
echo Starting FastAPI server on http://localhost:8000...
python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000
pause

