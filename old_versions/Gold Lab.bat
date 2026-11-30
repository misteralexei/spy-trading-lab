@echo off
rem Double-click this file to open Gold Lab.
rem A small console window starts minimized in the taskbar. Leave it open: the models train through it.
set TEMP=D:\ClaudeCodeFolder\temp
set TMP=D:\ClaudeCodeFolder\temp
set JOBLIB_TEMP_FOLDER=D:\ClaudeCodeFolder\temp
cd /d "%~dp0"
start "Gold Lab (keep open)" /min "D:\ClaudeCodeFolder\anaconda3\envs\trading\python.exe" "%~dp0gold_lab.py"
