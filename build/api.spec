# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the ANPR engine (onedir build of api.exe).

Build it through build/build.py - that script also stages model/, wsdl/,
build/web, hostname.json and pocketbase next to the exe, which this spec
deliberately does not bundle.

Why onedir and not onefile:
  the engine resolves every asset relative to the current working directory,
  and a onefile archive would unpack to a temp dir on every start (slow with
  a 74 MB model set, and pb_data/ + log.txt would end up in temp).

pool_disk / pathex:
  pathex points at engine/ so `import api` and its siblings resolve, and
  entry_api.py chdirs into the exe folder before that import.
"""

import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ENGINE = os.path.abspath(os.path.join(SPECPATH, "..", "engine"))


def _data(pkg):
    try:
        return collect_data_files(pkg)
    except Exception:
        return []


# plate_data.json is read via configParams.BASE_DIR, which in a frozen onedir
# build is the bundle directory (_internal), so it has to be shipped as data.
datas = [(os.path.join(ENGINE, "plate_data.json"), ".")]
datas += _data("ultralytics")      # ultralytics/cfg/default.yaml etc.
datas += _data("zeep")

hiddenimports = [
    # engine modules (imported by name from api/entry only)
    "api", "engines", "camera", "configParams", "plates", "onvifmaneger",
    "database.db_entries_utils",
    # onvif / relay / mail
    "zeep", "onvif", "wsdiscovery", "wsdiscovery.discovery", "nrcpy",
    "smtplib", "email.mime.text", "email.mime.multipart",
    # fastapi/uvicorn runtime backends
    "anyio._backends._asyncio",
]
hiddenimports += collect_submodules("uvicorn")

excludes = [
    "torch.test",
    "torch.utils.tensorboard",
    "tensorboard",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "tkinter.test",
]

a = Analysis(
    [os.path.join(SPECPATH, "entry_api.py")],
    pathex=[ENGINE],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="api",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,   # starter.py starts it with CREATE_NO_WINDOW, so the
                    # console stays hidden in normal use but stderr remains
                    # usable when api.exe is run by hand for debugging
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="PersianANPR",
)
