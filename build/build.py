"""Setup builder for the Persian ANPR engine.

Produces, from ``engine/api.py``:

    dist/PersianANPR/                       the app folder (api.exe + assets)
    dist/PersianANPR-portable-<ver>.zip     portable copy, nothing to install
    dist/PersianANPR-Setup-<ver>.exe        Inno Setup installer (optional)

Usage (from anywhere):

    python build/build.py --version 1.2.0
    python build/build.py --version 1.2.0 --installer
    python build/build.py --dry-run          # checks + staging plan only

Run it on Windows with the engine's dependencies already installed in the
active interpreter (``pip install -r engine/requirements.txt`` plus
``pip install pyinstaller``). The installer step additionally needs Inno
Setup 6.x (ISCC.exe) on PATH or in its default install folder.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

BUILD = Path(__file__).resolve().parent
REPO = BUILD.parent
ENGINE = REPO / "engine"
DIST = REPO / "dist"
WORK = BUILD / "work"
APP_DIR = DIST / "PersianANPR"

# Assets the engine opens relative to the exe folder at runtime.
RUNTIME_DIRS = ["model", "wsdl"]
OPTIONAL_FILES = ["pocketbase.exe", "pocketbase", "regions.json", "recordingmode"]
REQUIRED_FILES = ["hostname.json", "plate_data.json"]

ISCC_CANDIDATES = [
    r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    r"C:\Program Files\Inno Setup 6\ISCC.exe",
]


def log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def fail(msg: str) -> None:
    print(f"[build] ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def check_environment() -> None:
    if sys.version_info < (3, 10):
        fail(f"Python 3.10+ required, this is {sys.version.split()[0]}")
    if not (ENGINE / "api.py").is_file():
        fail(f"engine/api.py not found under {ENGINE}")
    if not (ENGINE / "entry_api.py").exists():
        pass  # entry point lives in build/

    dash_web = ENGINE / "build" / "web"
    if not dash_web.is_dir():
        fail(
            "engine/build/web is missing. api.py mounts it at /web/app and the "
            "app cannot start without it (build the Flutter web panel into "
            "engine/build/web first)."
        )
    if not (dash_web / "index.html").is_file():
        fail("engine/build/web/index.html is missing (StaticFiles(html=True))")

    model_dir = ENGINE / "model"
    if not model_dir.is_dir():
        fail("engine/model is missing (YOLO weights are required)")
    weights = [p.name for p in model_dir.iterdir()
               if p.suffix.lower() in (".pt", ".onnx")]
    if not weights:
        fail("engine/model contains no .pt/.onnx weights")
    log(f"models found: {', '.join(sorted(weights))}")

    for name in REQUIRED_FILES:
        if not (ENGINE / name).is_file():
            fail(f"engine/{name} is required at runtime")
    for name in RUNTIME_DIRS:
        if not (ENGINE / name).is_dir():
            fail(f"engine/{name}/ is required at runtime")

    if not any((ENGINE / n).exists() for n in ("pocketbase.exe", "pocketbase")):
        log("WARNING: no pocketbase binary in engine/ - settings and plate "
            "records need PocketBase; the app is started with "
            "`pocketbase serve --http=0.0.0.0:8090`, so it must be on PATH "
            "or copied next to api.exe before shipping.")

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        fail("PyInstaller is not installed: pip install pyinstaller")


def run(cmd: list[str], cwd: Path) -> None:
    log("$ " + " ".join(str(c) for c in cmd))
    res = subprocess.run([str(c) for c in cmd], cwd=str(cwd))
    if res.returncode != 0:
        fail(f"command failed with exit code {res.returncode}")


def build_exe(spec: str) -> None:
    run(
        [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm", "--clean",
            "--distpath", DIST,
            "--workpath", WORK / Path(spec).stem,
            spec,
        ],
        cwd=BUILD,
    )


def stage_assets() -> None:
    """Copy everything the frozen app resolves relative to its own folder."""
    if not APP_DIR.is_dir():
        fail(f"expected PyInstaller output in {APP_DIR}")

    starter = DIST / "starter.exe"
    if starter.is_file():
        shutil.copy2(starter, APP_DIR / "starter.exe")
        starter.unlink()
    else:
        log("WARNING: starter.exe was not produced; the installer will have "
            "no launcher shortcut")

    for name in RUNTIME_DIRS:
        src = ENGINE / name
        dst = APP_DIR / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        log(f"staged {name}/ ({human(dir_size(dst))})")

    # api.py mounts StaticFiles(directory="build/web") - keep that exact path.
    web_dst = APP_DIR / "build" / "web"
    if web_dst.exists():
        shutil.rmtree(web_dst)
    shutil.copytree(ENGINE / "build" / "web", web_dst)
    log(f"staged build/web ({human(dir_size(web_dst))})")

    for name in REQUIRED_FILES:
        shutil.copy2(ENGINE / name, APP_DIR / name)

    schema = REPO / "pb_schema.json"
    if schema.is_file():
        shutil.copy2(schema, APP_DIR / "pb_schema.json")

    for name in OPTIONAL_FILES:
        src = ENGINE / name
        if src.is_file():
            shutil.copy2(src, APP_DIR / name)
            log(f"staged {name}")


def make_zip(version: str) -> Path:
    log("creating portable archive...")
    base = DIST / f"PersianANPR-portable-{version}"
    archive = shutil.make_archive(str(base), "zip", root_dir=str(APP_DIR))
    path = Path(archive)
    log(f"portable: {path} ({human(path.stat().st_size)})")
    return path


def find_iscc() -> str | None:
    found = shutil.which("ISCC") or shutil.which("iscc")
    if found:
        return found
    for candidate in ISCC_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def make_installer(version: str) -> None:
    iscc = find_iscc()
    if not iscc:
        log("WARNING: Inno Setup (ISCC.exe) not found - skipping installer. "
            "Install Inno Setup 6 or pass --no-installer.")
        return
    run(
        [
            iscc,
            f"/DAppVersion={version}",
            f"/DSourceDir={APP_DIR}",
            str(BUILD / "installer.iss"),
        ],
        cwd=BUILD,
    )
    setup = DIST / f"PersianANPR-Setup-{version}.exe"
    if setup.is_file():
        log(f"installer: {setup} ({human(setup.stat().st_size)})")
    else:
        fail("ISCC finished but the setup.exe was not found in dist/")


def dry_run(version: str) -> None:
    log("dry run - no files are written")
    plan = [
        ("build api.exe (onedir)", f"{DIST / 'PersianANPR'}"),
        ("copy launcher", f"{DIST / 'starter.exe'} -> {APP_DIR / 'starter.exe'}"),
    ]
    for name in RUNTIME_DIRS:
        plan.append((f"stage {name}/",
                     human(dir_size(ENGINE / name))))
    plan.append(("stage build/web", human(dir_size(ENGINE / "build" / "web"))))
    for name in REQUIRED_FILES:
        plan.append((f"copy {name}", str(ENGINE / name)))
    for name in OPTIONAL_FILES:
        if (ENGINE / name).is_file():
            plan.append((f"copy {name}", str(ENGINE / name)))
    plan.append(("portable zip", f"{DIST / f'PersianANPR-portable-{version}.zip'}"))
    plan.append(("installer", f"{DIST / f'PersianANPR-Setup-{version}.exe'}"))
    for step, detail in plan:
        log(f"  {step:<26} {detail}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the ANPR engine setup")
    ap.add_argument("--version", default="1.0.0", help="product version")
    ap.add_argument("--installer", action="store_true",
                    help="also build the Inno Setup installer")
    ap.add_argument("--no-zip", action="store_true", help="skip the portable zip")
    ap.add_argument("--clean", action="store_true",
                    help="delete dist/ and build/work/ before building")
    ap.add_argument("--dry-run", action="store_true",
                    help="only run the checks and print the plan")
    ap.add_argument("--skip-api", action="store_true")
    ap.add_argument("--skip-starter", action="store_true")
    args = ap.parse_args()

    log(f"repo   {REPO}")
    log(f"python {sys.version.split()[0]} on {sys.platform}")

    check_environment()

    if args.dry_run:
        dry_run(args.version)
        return 0

    if args.clean:
        for path in (DIST, WORK):
            if path.exists():
                log(f"removing {path}")
                shutil.rmtree(path)

    if not args.skip_api:
        build_exe("api.spec")
    if not args.skip_starter:
        build_exe("starter.spec")

    stage_assets()

    if not args.no_zip:
        make_zip(args.version)
    if args.installer:
        make_installer(args.version)

    log(f"done - {APP_DIR} ({human(dir_size(APP_DIR))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
