# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for starter.exe - the small Tk control panel.

Onefile on purpose: it is a few KB, it carries no assets, and build.py drops
the result inside the api onedir folder so both live side by side.
starter.py resolves api.exe relative to its own location (not CWD), so the
shortcut's "Start in" folder does not matter.
"""

import os

a = Analysis(
    [os.path.join(SPECPATH, "..", "engine", "starter.py")],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "ultralytics", "cv2", "numpy", "matplotlib", "scipy"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="starter",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
