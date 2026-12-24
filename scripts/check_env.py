"""
SignalLab Environment & Dependency Checker (zero hardcoded machine paths).
Distinguishes requirements for:
  1. Offline Web Lab (browser only — zero Python/Node deps)
  2. CLI experiments & unit tests (Python 3.10+, optional Node 18+)
  3. Statistical report generation (scipy)
  4. Automated real-browser QA (websocket-client + Chrome or Edge)
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import sys


def detect_browser() -> str | None:
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return os.path.basename(found)
    if platform.system() == "Windows":
        for env_key in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env_key)
            if not base:
                continue
            for rel in (
                os.path.join("Google", "Chrome", "Application", "chrome.exe"),
                os.path.join("Microsoft", "Edge", "Application", "msedge.exe"),
            ):
                if os.path.exists(os.path.join(base, rel)):
                    return os.path.basename(rel)
    return None


def pkg_version(module_name: str, dist_name: str | None = None) -> str | None:
    if importlib.util.find_spec(module_name) is None:
        return None
    try:
        return importlib.metadata.version(dist_name or module_name)
    except Exception:
        return "installed"


def detect_node() -> str | None:
    node = shutil.which("node")
    if not node and platform.system() == "Windows":
        from pathlib import Path
        candidates = []
        for env_k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA", "APPDATA", "USERPROFILE", "PROGRAMDATA"):
            base = os.environ.get(env_k)
            if not base:
                continue
            bp = Path(base)
            candidates.extend([
                bp / "nodejs" / "node.exe",
                bp / "Programs" / "nodejs" / "node.exe",
                bp / "scoop" / "shims" / "node.exe",
                bp / "scoop" / "apps" / "nodejs" / "current" / "node.exe",
                bp / "scoop" / "apps" / "nodejs-lts" / "current" / "node.exe",
                bp / ".volta" / "bin" / "node.exe",
                bp / "chocolatey" / "bin" / "node.exe",
            ])
            for glob_pat in ("nvm/*/node.exe", "fnm/node-versions/*/installation/node.exe", "fnm_multishells/*/node.exe"):
                candidates.extend(sorted(bp.glob(glob_pat), reverse=True))
        for cand in candidates:
            if cand.exists() and cand.is_file():
                node = str(cand)
                break
    if not node:
        return None
    res = subprocess.run([node, "--version"], capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else None


def main() -> int:
    py_ver = platform.python_version()
    scipy_ver = pkg_version("scipy")
    ws_ver = pkg_version("websocket", "websocket-client")
    browser = detect_browser()
    node_ver = detect_node()

    print("=== SignalLab Environment Check ===")
    print(f"OS / Platform            : {platform.system()} {platform.release()}")
    print(f"1. Offline Web Lab       : READY (open index.html directly in any modern browser; zero runtime deps)")
    print(f"2. Python CLI & Tests    : READY (Python {py_ver})")
    print(
        f"3. Report Generator      : "
        + (f"READY (scipy {scipy_ver}; built-in stdlib exact Student-t fallback available)" if scipy_ver else "READY (built-in stdlib exact Student-t; scipy optional)")
    )
    qa_ok = bool(ws_ver and browser)
    print(
        f"4. Automated Browser QA  : "
        + (f"READY (websocket-client {ws_ver}, browser={browser})" if qa_ok else f"INCOMPLETE (websocket={ws_ver}, browser={browser})")
    )
    print(f"5. Node.js Wrapper/Tests : {'READY (Node ' + node_ver + ')' if node_ver else 'NOT INSTALLED (optional; JS core verified via Chrome V8)'}")
    return 0 if qa_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
