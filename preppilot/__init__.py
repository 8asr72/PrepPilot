"""PrepPilot: AI-Powered Technical Interview Preparation & RAG Platform."""

from __future__ import annotations

import os
import sys
from pathlib import Path

__version__ = "1.0.0"


def _register_windows_venv_dlls() -> None:
    """Ensure venv-bundled MSVC runtime DLLs (e.g. vcruntime140_threads.dll) load on Windows."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    prefix = Path(sys.prefix)
    for candidate in (prefix, prefix / "Scripts", prefix / "DLLs"):
        if candidate.exists():
            try:
                os.add_dll_directory(str(candidate))
            except OSError:
                pass


_register_windows_venv_dlls()
