# Beamforming Demo — Tkinter desktop

This folder now ships a Tkinter-based desktop demo: `beamforming_desktop_tk.py`.

Files related to the previous Streamlit / PySimpleGUI front-ends were retired to keep this repo focused on the Tkinter demo.

Requirements for running the Tkinter demo
- Python on Windows (Tkinter comes bundled with the standard CPython installer)
- matplotlib, numpy

Install prerequisites in your virtualenv:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the desktop app:

```powershell
python beamforming_desktop_tk.py
```

If you want me to package the Tkinter app into a Windows EXE using PyInstaller, I can add a `build.ps1` script and attempt a build.