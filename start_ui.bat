@echo off
cd /d "C:\Users\Lenovo\Downloads\Time Series"
call .venv\Scripts\activate.bat
echo Starting Streamlit UI on http://localhost:8501...
streamlit run frontend/streamlit_app.py --server.port 8501
pause

