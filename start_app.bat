@echo off
cd /d "C:\Users\ADMIN\Desktop\healthcare-cost-analytics"

start "FastAPI Backend (:8000)" cmd /k ".venv\Scripts\activate.bat && uvicorn src.api:app --reload --port 8000"
start "Streamlit Dashboard (:8501)" cmd /k ".venv\Scripts\activate.bat && streamlit run src\app.py"
start "React Frontend (:5173)" cmd /k "cd /d C:\Users\ADMIN\Desktop\healthcare-cost-analytics\frontend && npm run dev"

echo Launched FastAPI (:8000), Streamlit (:8501), and React (:5173).