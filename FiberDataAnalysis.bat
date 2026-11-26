@echo off
rem Double-click to start Fiber Data Analysis (uses the project's .venv)
cd /d "%~dp0"
start "" "%~dp0.venv\Scripts\pythonw.exe" -m fiberdata
