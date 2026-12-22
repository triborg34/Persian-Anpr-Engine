"""Frozen entry point for the ANPR engine (PyInstaller target).

Every runtime path inside the engine is relative to the *current working
directory*: ``model/``, ``wsdl/``, ``build/web``, ``hostname.json``,
``log.txt`` and PocketBase's ``pb_data/``. A frozen build therefore has to
chdir into the folder that holds the executable before ``api`` is imported,
otherwise model loading fails no matter what the shortcut does.

Run from source with:  python build/entry_api.py
"""

import json
import os
import sys
import traceback


def app_dir() -> str:
    """Folder that holds api.exe (frozen) or the engine sources (dev)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    here = os.path.dirname(os.path.abspath(__file__))          # build/
    return os.path.join(os.path.dirname(here), "engine")       # engine/


def read_port(default: int = 8000) -> int:
    try:
        with open("hostname.json", "r", encoding="utf-8") as f:
            return int(json.load(f)["port"])
    except Exception:
        return default


def _fatal(err: BaseException) -> None:
    """No console in some builds: leave evidence and tell the operator."""
    try:
        with open(os.path.join(os.getcwd(), "crash.log"), "a",
                  encoding="utf-8") as f:
            f.write("\n=== startup failure ===\n")
            f.write(traceback.format_exc())
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(
                0, f"{err}\n\nDetails in crash.log", "ANPR engine failed", 0x10)
        except Exception:
            pass


def main() -> int:
    os.chdir(app_dir())
    os.environ.setdefault("ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS", "1")

    try:
        import uvicorn
        from api import app          # api.py configures logging + mounts build/web

        port = read_port()
        uvicorn.run(app, host="0.0.0.0", port=port,
                    log_level="info", log_config=None)
    except BaseException as e:       # also catch RuntimeError from startup
        _fatal(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
