@echo off
echo Installing all dependencies...
cd /d "C:\Users\Lenovo\Downloads\Time Series"
call .venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Installation complete! Now you can run start_api.bat and start_ui.bat
pause

