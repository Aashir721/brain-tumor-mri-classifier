# Sharing the project

How to give this web app to someone else, and how they run it.

## What to share

Share the `Python` folder **without** these:

| Leave out | Why |
|---|---|
| `.venv/` | It only works on the computer that made it. `run.py` builds a new one. |
| `__pycache__/` | Python creates it again by itself. |
| Files inside `uploads/` | Temporary files only. |

The model file `models/brain_tumor_model.h5` (~92 MB) **must** be included. The app cannot work without it.

To make a ZIP, open PowerShell inside the `Python` folder and run:

```powershell
Get-ChildItem -Exclude .venv, __pycache__ | Compress-Archive -DestinationPath ..\Brain_Tumor_Web_App.zip
```

## How the other person runs it

They need Windows, Python 3.13 and an internet connection for the first start.

1. Extract the ZIP.
2. Double-click `run.py`, or run `python run.py`.
3. Press **Start**. The first start downloads the libraries (about 400 MB) and can take a while.
4. The app opens in the browser at http://127.0.0.1:5000.
5. Try it with a scan from `data/sample_images/`.

The manual steps, the exact library versions and the fixes for common problems are in [README.md](../README.md).
