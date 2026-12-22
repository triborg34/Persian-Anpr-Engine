# Setup builder

Builds a shippable Windows product out of `engine/api.py`.

```
dist/PersianANPR/                        app folder: api.exe + _internal/ + assets
dist/PersianANPR-portable-<ver>.zip      portable copy
dist/PersianANPR-Setup-<ver>.exe         Inno Setup installer (--installer)
```

## Requirements (on the build machine)

- Windows x64, Python 3.10+
- engine dependencies installed in the active interpreter, plus
  `pip install pyinstaller`
  - `engine/requirements.txt` cannot be installed as-is: it pins three
    versions that do not exist on PyPI (`pandas==3.0.3`, `numpy==2.4.6`,
    `onnxruntime-gpu==1.24.1`) and lists Windows-only build tools. Install
    what the engine actually imports (fastapi, uvicorn, ultralytics, torch,
    opencv-python, requests, psutil, python-dotenv, onvif-zeep, WSDiscovery,
    nrcpy) or fix the pins first.
- `engine/build/web/` — the Flutter web panel must already be built there
  (`api.py` mounts it at `/web/app`; the app refuses to start without it)
- `engine/model/` — the YOLO weights (`yolov8n.pt`, `plate_det_model.pt`,
  `chars_best_v26.pt`, or the `.onnx`/OpenVINO variants)
- `engine/pocketbase.exe` — settings and plate records live in PocketBase;
  the engine starts it with `pocketbase serve --http=0.0.0.0:8090`, so it must
  sit next to `api.exe` (the builder copies it) or be on `PATH`
- optional: Inno Setup 6.x (`ISCC.exe`) for the installer step

## Build

```bat
python build\build.py --dry-run                  :: checks + staging plan, writes nothing
python build\build.py --version 1.2.0 --clean    :: app folder + portable zip
python build\build.py --version 1.2.0 --installer  :: also the setup.exe
```

`--skip-api`, `--skip-starter`, `--no-zip` exist for quick iteration.

## What ends up in the app folder

| item | why |
|---|---|
| `api.exe`, `_internal/` | PyInstaller onedir build of `entry_api.py` |
| `starter.exe` | Tk control panel (start/stop/reset); resolves `api.exe` next to itself |
| `model/`, `wsdl/` | resolved relative to the working directory |
| `build/web/` | must keep this exact path: `StaticFiles(directory="build/web")` |
| `hostname.json` | API port, read at startup and rewritten on shutdown |
| `plate_data.json` | read via `configParams.BASE_DIR`; also shipped inside `_internal/` |
| `pb_schema.json` | PocketBase collection schema for a fresh install |
| `pocketbase.exe` | copied if present in `engine/` |

Onedir is deliberate: the engine resolves every asset relative to the current
working directory, and `entry_api.py` chdirs into the exe folder before
importing `api`. A onefile build would unpack to `%TEMP%` on every start, take
seconds to boot with a 60 MB model set, and scatter `pb_data/` and `log.txt`
there.

## Installer notes

`installer.iss` installs per-user into `%LOCALAPPDATA%\Programs\PersianANPR`.
That is not cosmetic: the engine writes `log.txt`, `hostname.json` and
PocketBase's `pb_data/` next to `api.exe`, which fails under `Program Files`
without admin rights. Uninstall keeps `pb_data/` (plate database + settings)
and removes only runtime leftovers.

## If you hit a build problem

- **`RuntimeError: Directory 'build/web' does not exist`** — a stale portable
  folder from an older build; the web panel is missing.
- **`Failed to load core YOLO models`** — the weights are missing from the app
  folder, or the process was started with a working directory that is not the
  install folder (always launch `starter.exe`/`api.exe` from the app folder;
  the Start Menu shortcut sets `WorkingDir`).
- **Exe starts and exits immediately** — a `crash.log` appears next to
  `api.exe` with the traceback.
- **Huge build (2–3 GB)** — PyTorch dominates. Either ship the ONNX weights
  with `onnxruntime` only, or trim `excludes` in `api.spec` further.
