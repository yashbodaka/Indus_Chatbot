@echo off
echo ==========================================
echo   INDUS COLLEGE AI CHATBOT
echo ==========================================
echo.
echo Starting application...
echo Opening browser at http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo ==========================================
echo.

call venv\Scripts\activate.bat
cd backend
python app.py

pause
