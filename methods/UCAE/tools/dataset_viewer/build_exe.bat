@echo off
rem Makes DatasetViewer.exe in AI-CAE4ALL\output\ucae\tools (needs: pip install pyinstaller numpy h5py)
cd /d "%~dp0"
set B=%~dp0..\..\..\..\output\ucae\archive\experiments\ucae_v1\research_20261224_structural_data\build
set D=%~dp0..\..\..\..\output\ucae\tools
set W=%TEMP%\dataset_viewer_build
python -m PyInstaller --noconfirm --onefile --windowed --name DatasetViewer --distpath "%D%" --workpath "%W%" --specpath "%W%" --add-data "%~dp0web;web" --paths "%B%" --paths "%B%\gallery" --hidden-import materials --hidden-import names_ko --exclude-module scipy --exclude-module torch --exclude-module matplotlib --exclude-module pandas --exclude-module PIL --exclude-module tkinter --exclude-module IPython --exclude-module numba --exclude-module pytest app.py
if errorlevel 1 exit /b 1
rmdir /s /q "%W%"
echo DatasetViewer.exe is ready in %D%
