@echo off
REM Activate your Conda environment
call conda activate clientforge

REM Go to your project folder
cd C:\ClientForgeAI

REM Open Swagger UI in your default browser
start "" http://127.0.0.1:8000/docs

REM Start the FastAPI server
uvicorn app:app --reload