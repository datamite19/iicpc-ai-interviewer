from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.llm.cuda_runtime import (
    activate_cuda_site,
    cuda_wheel_for_version,
    detect_cuda_runtime_version,
    detect_cuda_wheel,
)


def test_cuda_12_runtime_selects_cu124_wheel() -> None:
    wheel = cuda_wheel_for_version("12.4")

    assert wheel.runtime_version == "12.4"
    assert wheel.tag == "cu124"
    assert wheel.index_url.endswith("/cu124")
    assert wheel.target_name.endswith("_cu124")


def test_cuda_13_runtime_selects_cu130_wheel() -> None:
    wheel = cuda_wheel_for_version("13.0")

    assert wheel.runtime_version == "13.0"
    assert wheel.tag == "cu130"
    assert wheel.index_url == "https://abetlen.github.io/llama-cpp-python/whl/cu130"
    assert wheel.target_name.endswith("_cu130")


def test_unsupported_cuda_runtime_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="No configured CUDA wheel"):
        cuda_wheel_for_version("13.1")


def test_runtime_override_selects_wheel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IICPC_CUDA_TOOLKIT_VERSION", "13.0")

    assert detect_cuda_runtime_version() == "13.0"
    assert detect_cuda_wheel().tag == "cu130"


def test_cudart_soname_detects_cuda_13(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IICPC_CUDA_TOOLKIT_VERSION", raising=False)
    monkeypatch.setattr("src.llm.cuda_runtime.ctypes.util.find_library", lambda name: "libcudart.so.13")

    assert detect_cuda_runtime_version() == "13.0"


def test_cuda_target_is_inherited_by_subprocesses(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "isolated-cu130"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["/repo", "/starter-kit"]))

    activate_cuda_site(target)

    assert sys.path[0] == str(target.resolve())
    assert os.environ["PYTHONPATH"].split(os.pathsep) == [
        str(target.resolve()), "/repo", "/starter-kit"
    ]


def test_cuda_target_rejects_already_loaded_different_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(__file__="/old/cu124/llama_cpp/__init__.py"))

    with pytest.raises(RuntimeError, match="restart the kernel"):
        activate_cuda_site(tmp_path / "cu130")
