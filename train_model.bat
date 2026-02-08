@echo off
echo Training the AQI forecast model...
cd /d "C:\Users\Lenovo\Downloads\Time Series"
call .venv\Scripts\activate.bat
set PYTHONPATH=%CD%
python -m src.train_model
echo.
echo Training complete! Model saved to models\model.joblib
pause


