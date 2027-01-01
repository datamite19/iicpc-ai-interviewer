"""Detect the local CUDA runtime and select a matching llama.cpp wheel.

Kaggle and Docker have separate CUDA configurations. This module is used only
by Kaggle setup cells; Docker continues to use its explicitly pinned cu124
runtime dependency lock.
"""

from __future__ import annotations

import ctypes.util
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
import sys


_WHEEL_INDEX = {
    "12": "https://abetlen.github.io/llama-cpp-python/whl/cu124",
    "13.0": "https://abetlen.github.io/llama-cpp-python/whl/cu130",
}


@dataclass(frozen=True)
class CudaWheel:
    runtime_version: str
    tag: str
    index_url: str
    target_name: str


def _version_from_text(value: str) -> str | None:
    match = re.search(r"(?:release\s+|version\s*[:=]?\s*)?(\d+)\.(\d+)", value, re.IGNORECASE)
    return f"{match.group(1)}.{match.group(2)}" if match else None


def detect_cuda_runtime_version() -> str:
    """Return the installed toolkit/runtime version, failing closed if unknown."""

    override = os.environ.get("IICPC_CUDA_TOOLKIT_VERSION")
    if override:
        version = _version_from_text(override)
        if version:
            return version
        raise RuntimeError(f"Invalid IICPC_CUDA_TOOLKIT_VERSION: {override!r}")

    # The loaded shared-library SONAME is the strongest signal for the library
    # that llama.cpp will actually need at import time (for example .so.13).
    cudart = ctypes.util.find_library("cudart") or ""
    match = re.search(r"libcudart\.so\.(\d+)(?:\.(\d+))?", cudart)
    if match:
        major, minor = match.groups()
        return f"{major}.{minor or ('0' if major == '13' else '4')}"

    nvcc = shutil.which("nvcc")
    if nvcc:
        try:
            result = subprocess.run(
                [nvcc, "--version"], capture_output=True, text=True, check=True, timeout=10
            )
            version = _version_from_text(result.stdout + "\n" + result.stderr)
            if version:
                return version
        except (OSError, subprocess.SubprocessError):
            pass

    roots = []
    for variable in ("CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"):
        value = os.environ.get(variable)
        if value:
            roots.append(Path(value))
    roots.extend((Path("/usr/local/cuda"), *Path("/usr/local").glob("cuda-*")))
    for root in roots:
        for name in ("version.json", "version.txt"):
            path = root / name
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if name == "version.json":
                try:
                    data = json.loads(content)
                    content += " " + str(data.get("cuda", {}).get("version", ""))
                except (AttributeError, json.JSONDecodeError):
                    pass
            version = _version_from_text(content)
            if version:
                return version

    raise RuntimeError(
        "Unable to detect the CUDA runtime (checked libcudart SONAME, nvcc, and CUDA version files). "
        "Set IICPC_CUDA_TOOLKIT_VERSION explicitly; no CPU fallback is allowed."
    )


def cuda_wheel_for_version(runtime_version: str) -> CudaWheel:
    """Map a detected toolkit version to an official binary wheel index."""

    version = _version_from_text(runtime_version)
    if version is None:
        raise ValueError(f"Invalid CUDA runtime version: {runtime_version!r}")
    major, minor = version.split(".")
    tag = "cu124" if major == "12" else "cu130" if version == "13.0" else None
    if tag is None:
        raise RuntimeError(f"No configured CUDA wheel index for runtime {version}")
    return CudaWheel(
        runtime_version=version,
        tag=tag,
        index_url=_WHEEL_INDEX[major if major == "12" else version],
        target_name=f"iicpc_llama_cuda_0_3_37_{tag}",
    )


def detect_cuda_wheel() -> CudaWheel:
    return cuda_wheel_for_version(detect_cuda_runtime_version())


def activate_cuda_site(site: str | Path) -> None:
    """Use one isolated target in this kernel and all inherited subprocesses."""

    target = str(Path(site).resolve())
    loaded = sys.modules.get("llama_cpp")
    loaded_file = getattr(loaded, "__file__", None) if loaded is not None else None
    if loaded_file and not Path(loaded_file).resolve().is_relative_to(Path(target)):
        raise RuntimeError(
            f"A different llama_cpp build is already loaded from {loaded_file}; restart the kernel."
        )
    sys.path[:] = [entry for entry in sys.path if not entry or str(Path(entry).resolve()) != target]
    sys.path.insert(0, target)
    inherited = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    inherited = [entry for entry in inherited if str(Path(entry).resolve()) != target]
    os.environ["PYTHONPATH"] = os.pathsep.join([target, *inherited])
