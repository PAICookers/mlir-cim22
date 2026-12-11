"""Exercise Windows model linking without changing the real VS installation."""

import os
from pathlib import Path

import pytest

from cim22 import _toolchain
from cim22._toolchain import model_linker


def test_explicit_driver_keeps_callers_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CIM22_CC", "custom-driver")
    assert model_linker() == ("custom-driver", None)


@pytest.mark.skipif(os.name != "nt", reason="Windows toolchain")
def test_missing_installer_explains_dependency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("CIM22_CC", raising=False)
    monkeypatch.delenv("LIB", raising=False)
    monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path))
    with pytest.raises(ValueError, match="Visual Studio Installer"):
        model_linker()


@pytest.mark.skipif(os.name != "nt", reason="Windows toolchain")
def test_side_by_side_msvc_discovery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Try older installations, keep Unicode paths and cache only success."""
    monkeypatch.delenv("CIM22_CC", raising=False)
    actual_driver, discovered = model_linker()
    actual = discovered or os.environ
    monkeypatch.setenv("TEST_VC_PATH", actual["PATH"])
    monkeypatch.setenv("TEST_VC_LIB", actual["LIB"])
    monkeypatch.setenv("TEST_VC_INCLUDE", actual["INCLUDE"])
    monkeypatch.setenv("VSCMD_ARG_TGT_ARCH", "x86")
    monkeypatch.setenv("MULTILINE", "first\nLIB=bogus")
    newest = tmp_path / "missing SDK"
    older = tmp_path / "VS 工具 & IDE"
    batch = (
        '@echo off\nset "PATH=%TEST_VC_PATH%"\n'
        'set "INCLUDE=%TEST_VC_INCLUDE%"\n'
        'set "VSCMD_ARG_TGT_ARCH=x64"\n'
    )
    for install in (newest, older):
        build = install / "VC/Auxiliary/Build"
        build.mkdir(parents=True)
        (build / "vcvarsall.bat").write_text(
            batch + 'set "LIB=%~dp0missing"\n', encoding="ascii"
        )

    queries = []

    def installations(env: dict[str, str]) -> list[str]:
        queries.append(env["VSCMD_ARG_TGT_ARCH"])
        return [str(newest), str(older)]

    monkeypatch.setattr(_toolchain, "_msvc_installations", installations)
    with pytest.raises(ValueError, match=r"Windows 10 or 11 SDK"):
        model_linker()
    (older / "VC/Auxiliary/Build/vcvarsall.bat").write_text(
        batch + 'set "LIB=%TEST_VC_LIB%"\n', encoding="ascii"
    )
    driver, env = model_linker()
    assert driver == actual_driver
    assert env is not None and env["LIB"] == actual["LIB"]
    assert env["MULTILINE"] == "first\nLIB=bogus"
    env["LIB"] = "caller edit"
    assert model_linker()[1]["LIB"] == actual["LIB"]
    assert queries == ["x86", "x86"]
    assert os.environ["VSCMD_ARG_TGT_ARCH"] == "x86"

    monkeypatch.setenv("VSCMD_ARG_TGT_ARCH", "x64")
    monkeypatch.setenv("LIB", actual["LIB"])
    monkeypatch.setenv("PATH", actual["PATH"])
    assert model_linker() == (driver, None)
    monkeypatch.delenv("VSCMD_ARG_TGT_ARCH")
    assert model_linker() == (driver, None)
