from __future__ import annotations

import importlib.util
import os
import stat
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_relocate_module():
    spec = importlib.util.spec_from_file_location(
        "relocate_venv", REPO_ROOT / "localai-backend" / "relocate_venv.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_backend(tmp_path: Path) -> Path:
    backend = tmp_path / "backend"
    (backend / "python" / "bin").mkdir(parents=True)
    python3 = backend / "python" / "bin" / "python3"
    python3.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    python3.chmod(python3.stat().st_mode | stat.S_IEXEC)

    venv_bin = backend / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    (backend / "venv" / "pyvenv.cfg").write_text(
        "home = /backends/vllm-mineru/python\nimplementation = CPython\nversion_info = 3.10.18\n",
        encoding="utf-8",
    )
    # Absolute shebang as written by uv pip install
    script = venv_bin / "vllm"
    script.write_text("#!/backend/venv/bin/python\nimport sys\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    # Unrelated shebang must be left alone
    other = venv_bin / "other"
    other.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    (venv_bin / "python3").symlink_to(python3)
    (venv_bin / "python").symlink_to("python3")
    return backend


def test_finalize_restores_relocatable_layout(tmp_path):
    mod = load_relocate_module()
    backend = _make_backend(tmp_path)

    mod.finalize(backend)

    cfg = (backend / "venv" / "pyvenv.cfg").read_text(encoding="utf-8")
    assert "home = ../python" in cfg

    python3_link = backend / "venv" / "bin" / "python3"
    assert python3_link.is_symlink()
    assert os.readlink(python3_link) == "../../python/bin/python3"
    assert os.readlink(backend / "venv" / "bin" / "python") == "python3"

    assert (backend / "venv" / "bin" / "vllm").read_text(encoding="utf-8").startswith(
        "#!/usr/bin/env python3\n"
    )
    assert (backend / "venv" / "bin" / "other").read_text(encoding="utf-8").startswith("#!/bin/sh\n")


def test_prepare_points_venv_at_abs_python(tmp_path):
    mod = load_relocate_module()
    backend = _make_backend(tmp_path)
    mod.finalize(backend)

    mod.prepare(backend)

    cfg = (backend / "venv" / "pyvenv.cfg").read_text(encoding="utf-8")
    assert f"home = {backend / 'python'}" in cfg
    assert (backend / "venv" / "bin" / "python3").resolve() == (backend / "python" / "bin" / "python3").resolve()


def test_finalize_is_idempotent(tmp_path):
    mod = load_relocate_module()
    backend = _make_backend(tmp_path)
    mod.finalize(backend)
    first = {
        p.name: (os.readlink(p) if p.is_symlink() else p.read_text(encoding="utf-8", errors="ignore"))
        for p in sorted((backend / "venv" / "bin").iterdir())
    }
    mod.finalize(backend)
    second = {
        p.name: (os.readlink(p) if p.is_symlink() else p.read_text(encoding="utf-8", errors="ignore"))
        for p in sorted((backend / "venv" / "bin").iterdir())
    }
    assert first == second
