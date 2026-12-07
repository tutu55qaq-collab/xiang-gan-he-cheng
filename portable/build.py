"""Build a relocatable ZIP with the currently tested Windows x64 Python environment."""

import argparse
import hashlib
import platform
import shutil
import sys
import tempfile
import zipfile
from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


ROOT = Path(__file__).resolve().parents[1]


def copy_dependencies(destination):
    pending = [
        Requirement(line).name
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line.strip()
    ]
    versions = {}
    while pending:
        name = canonicalize_name(pending.pop())
        if name in versions:
            continue
        dist = distribution(name)
        versions[name] = dist.version
        for entry in dist.files or ():
            if (
                ".." in entry.parts
                or entry.is_absolute()
                or entry.suffix == ".pyc"
                or "__pycache__" in entry.parts
            ):
                continue
            target = destination / entry
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dist.locate_file(entry), target)
        for spec in map(Requirement, dist.requires or []):
            if spec.marker is None or spec.marker.evaluate({"extra": ""}):
                pending.append(spec.name)
    return versions


def build(output):
    if (
        sys.platform != "win32"
        or platform.machine().upper() not in {"AMD64", "X86_64"}
        or sys.maxsize <= 2**32
    ):
        raise SystemExit("A Windows x64 Python environment is required.")
    base = Path(sys.base_prefix)
    dll = f"python{sys.version_info.major}{sys.version_info.minor}"
    with tempfile.TemporaryDirectory(prefix="coherent-portable-") as tmp:
        app = Path(tmp) / "Coherent-SPGD"
        runtime = app / "runtime"
        runtime.mkdir(parents=True)
        for file in [
            "python.exe",
            dll + ".dll",
            "python3.dll",
            "LICENSE.txt",
            *[x.name for x in base.glob("vcruntime*.dll")],
        ]:
            shutil.copy2(base / file, runtime / file)
        shutil.copytree(
            base / "DLLs",
            runtime / "DLLs",
            ignore=shutil.ignore_patterns(
                "_test*", "*_test.pyd", "*tk*.dll", "*tcl*.dll", "_tkinter.pyd"
            ),
        )
        shutil.copytree(
            base / "Lib",
            runtime / "Lib",
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                "site-packages",
                "test",
                "tests",
                "idlelib",
                "tkinter",
                "turtledemo",
                "ensurepip",
            ),
        )
        versions = copy_dependencies(runtime / "Lib" / "site-packages")
        (runtime / (dll + "._pth")).write_text(".\nDLLs\nLib\nLib/site-packages\n..\n", encoding="ascii")
        for folder in ["coherent", "docs", "tests"]:
            shutil.copytree(
                ROOT / folder, app / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
        for name in ["README.md", "spgd_9310_scintillation_index.py"]:
            shutil.copy2(ROOT / name, app / name)
        shutil.copy2(ROOT / "portable/menu.py", app / "portable_menu.py")
        (app / "启动.cmd").write_bytes(
            (ROOT / "portable/start.cmd")
            .read_text(encoding="ascii")
            .replace("\n", "\r\n")
            .encode("ascii")
        )
        (app / "使用说明.txt").write_text(
            (ROOT / "portable/使用说明.txt").read_text(encoding="utf-8"), encoding="utf-8-sig"
        )
        (app / "runtime-versions.txt").write_text(
            f"Python {platform.python_version()} (Windows x64)\n"
            + "".join(f"{k}=={v}\n" for k, v in sorted(versions.items())),
            encoding="ascii",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for file in sorted(app.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(app.parent))
    print(output, output.stat().st_size, hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zip_path", type=Path)
    build(parser.parse_args().zip_path)
