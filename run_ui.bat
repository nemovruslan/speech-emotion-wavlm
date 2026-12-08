@echo off
cd /d "%~dp0"
start "" http://localhost:8501
.venv\Scripts\python.exe -m streamlit run src\ser\app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
