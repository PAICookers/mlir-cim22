"""Resolve the C driver and its child environment for native model linking."""

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory


def _x64_driver(env: dict[str, str]) -> str | None:
    """Prove the driver and CRT/SDK can link an x64 DLL in this environment."""
    if env.get("VSCMD_ARG_TGT_ARCH", "x64").lower() not in {"x64", "amd64"}:
        return None
    if not env.get("LIB"):
        return None
    # Resolve before changing cwd. Only explicit absolute PATH entries
    # belong to the configured toolchain search path.
    candidates = (
        Path(entry.strip('"')) / "cl.exe"
        for entry in env.get("PATH", "").split(";")
    )
    driver = next(
        (p for p in candidates if p.is_absolute() and p.is_file()), None
    )
    if driver is None:
        return None
    with TemporaryDirectory(prefix="cim22-msvc-") as folder:
        source = Path(folder) / "probe.c"
        source.write_text(
            "__declspec(dllexport) int probe(void) { return 0; }\n",
            encoding="ascii",
        )
        try:
            result = subprocess.run(
                [
                    driver,
                    "/nologo",
                    "/LD",
                    "/MD",
                    "probe.c",
                    "/link",
                    "/MACHINE:X64",
                ],
                cwd=folder,
                env=env,
                capture_output=True,
            )
        except OSError:
            return None
        if result.returncode == 0 and source.with_suffix(".dll").is_file():
            return str(driver)
    return None


def _msvc_installations(env: dict[str, str]) -> list[str]:
    locator = (
        Path(env["PROGRAMFILES(X86)"])
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    try:
        return subprocess.check_output(
            [
                str(locator),
                "-sort",
                "-prerelease",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
                "-utf8",
            ],
            env=env,
            encoding="utf-8-sig",
        ).splitlines()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(
            f"Cannot run {locator}. Install or repair Visual Studio Installer "
            "with Desktop development with C++ and a Windows SDK."
        ) from exc


@lru_cache(maxsize=1)
def _windows_linker(
    environment: tuple[tuple[str, str], ...],
) -> tuple[str, dict[str, str] | None]:
    """Cache one successful discovery for the same caller environment."""
    env = dict(environment)
    if driver := _x64_driver(env):
        return driver, None
    tried = []
    for install in _msvc_installations(env):
        # Keep installation paths out of cmd syntax. Read only the settings
        # used by cl/link; unrelated caller variables can contain newlines.
        try:
            settings = subprocess.check_output(
                [
                    env["COMSPEC"],
                    "/d",
                    "/u",
                    "/c",
                    r"call .\vcvarsall.bat amd64 >nul && "
                    "set PATH && set LIB && set INCLUDE && set VSCMD_ARG_TGT_ARCH",
                ],
                cwd=Path(install) / "VC" / "Auxiliary" / "Build",
                env=env,
                encoding="utf-16le",
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            tried.append(f"{install} ({exc})")
            continue
        changes = {}
        for line in settings.splitlines():
            key, _, value = line.partition("=")
            if key.upper() in {
                "PATH",
                "LIB",
                "LIBPATH",
                "INCLUDE",
                "VSCMD_ARG_TGT_ARCH",
            }:
                changes[key.upper()] = value
        if driver := _x64_driver(env | changes):
            return driver, changes
        tried.append(f"{install} (could not link an x64 DLL)")
    detail = "; ".join(tried) or "no installation with x64 C++ tools"
    raise ValueError(
        "CIM22 model linking requires MSVC x64 and a Windows 10 or 11 SDK. "
        "Select Desktop development with C++ in Visual Studio Installer. "
        f"Checked: {detail}"
    )


def model_linker() -> tuple[str, dict[str, str] | None]:
    """Resolve the driver and optional child environment for one link."""
    if override := os.environ.get("CIM22_CC"):
        return override, None
    if os.name != "nt":
        if cc := shutil.which("cc"):
            return cc, None
        raise ValueError("CIM22 model linking needs cc or CIM22_CC")
    env = os.environ.copy()
    try:
        driver, changes = _windows_linker(tuple(sorted(env.items())))
    except KeyError as exc:
        raise ValueError(
            f"Missing Windows environment variable: {exc}"
        ) from exc
    return driver, env | changes if changes is not None else None
