@echo off
REM Starts the news scraper (venv + main.py). Double-click this file to run.
cd /d "%~dp0"
call venv\Scripts\activate.bat
python Scraping\main.py
echo.
echo Scraper finished. You can close this window.
pause
