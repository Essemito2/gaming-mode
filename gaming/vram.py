"""Best-effort GPU/RAM usage snapshot for ``gaming status``.

Every probe is optional: missing tooling is reported, never fatal. The model
status from the router (loaded/unloaded) is the primary, platform-proof
indicator of VRAM state; these counters are the friendly extra.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], timeout: float = 5.0) -> str:
    # Only the binary must exist in PATH: flags ("-h", "--query-gpu=...")
    # make shutil.which() return None and would kill every probed command.
    if not shutil.which(cmd[0]):
        return ""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout or ""
    except Exception:
        return ""


def _nvidia() -> dict | None:
    out = _run(["nvidia-smi", "--query-gpu=memory.used,memory.total,name",
                "--format=csv,noheader,nounits"])
    if not out.strip():
        return None
    parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
    if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
        return {"vendor": "NVIDIA", "name": parts[2],
                "used_mb": int(parts[0]), "total_mb": int(parts[1])}
    return None


def _mb(value: int) -> int:
    """Convert amdgpu mem_info_vram_* counters to MB.

    Older kernels expose the counters in KB, newer ones in bytes; detect by
    magnitude (a real card never exceeds 1e9 KB, and 1e9 bytes ~ 1 GB is a
    sane floor for VRAM totals).
    """
    return value // 1048576 if value > 1_000_000_000 else value // 1024


def _amd(drm_root: str = "/sys/class/drm") -> dict | None:
    out = _run(["rocm-smi", "--showmeminfo", "vram"])
    total = re.search(r"VRAM Total Memory:\s*(\d+)\s*MB", out)
    used = re.search(r"VRAM Total Used Memory:\s*(\d+)\s*MB", out)
    if total and used:
        return {"vendor": "AMD", "name": "AMD GPU",
                "used_mb": int(used.group(1)), "total_mb": int(total.group(1))}
    drm = Path(drm_root)
    if drm.is_dir():
        for card in sorted(drm.glob("card*")):
            # Older kernels expose the counters directly under the card node,
            # newer ones (e.g. 7.x with amdgpu) under card/device/.
            for base in (card, card / "device"):
                used_f, total_f = base / "mem_info_vram_used", base / "mem_info_vram_total"
                try:
                    if used_f.is_file() and total_f.is_file():
                        total_raw = int(total_f.read_text().strip())
                        if total_raw > 0:
                            return {"vendor": "AMD", "name": card.name,
                                    "used_mb": _mb(int(used_f.read_text().strip())),
                                    "total_mb": _mb(total_raw)}
                except (OSError, ValueError):
                    continue
    return None


def _human_kb(kb: float) -> str:
    """Human-readable size from kB (``15.4 GiB`` style)."""
    val = float(kb)
    for unit in ("KiB", "MiB", "GiB"):
        if val < 1024:
            return f"{int(val)} {unit}" if unit == "KiB" else f"{val:.1f} {unit}"
        val /= 1024
    return f"{val:.1f} TiB"


def _system_ram() -> dict | None:
    """System RAM, dispatched per platform. See the per-platform probes below."""
    if os.name == "nt":
        return _windows_ram()
    if sys.platform == "darwin":
        return _macos_ram()
    return _linux_ram()


def _linux_ram() -> dict | None:
    out = _run(["free", "-h"])
    for line in out.splitlines():
        if line.startswith("Mem:"):
            parts = line.split()
            if len(parts) >= 7:
                return {"available": parts[6], "total": parts[1], "used": parts[2]}
    # Fallback without external binaries: /proc/meminfo (values in kB).
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
    except OSError:
        return None
    vals = {}
    for line in lines:
        key, sep, rest = line.partition(":")
        if sep and key in ("MemTotal", "MemAvailable") and rest.split():
            vals[key] = int(rest.split()[0])
    if "MemTotal" in vals and "MemAvailable" in vals:
        return {"available": _human_kb(vals["MemAvailable"]),
                "total": _human_kb(vals["MemTotal"]),
                "used": _human_kb(max(vals["MemTotal"] - vals["MemAvailable"], 0))}
    return None


def _macos_ram() -> dict | None:
    total = _run(["sysctl", "-n", "hw.memsize"]).strip()
    if not total.isdigit():
        return None
    total_kb = int(total) // 1024
    # memory_pressure reports the OS's own free percentage (compressed memory
    # accounted); fall back to raw Pages free when the tool is unavailable.
    m = re.search(r"System-wide memory free percentage:\s+([\d.]+)%",
                  _run(["memory_pressure"]))
    if m:
        avail_kb = total_kb * float(m.group(1)) / 100.0
    else:
        p = re.search(r"Pages free:\s*(\d+)", _run(["vm_stat"]))
        if not p:
            return None
        avail_kb = int(p.group(1)) * 4  # 4 KiB pages
    return {"available": _human_kb(avail_kb), "total": _human_kb(total_kb),
            "used": "n/a"}


def _windows_ram() -> dict | None:
    # PowerShell CIM (WMIC was removed from Windows 11); sizes in kB.
    # Output encoding is version-dependent (UTF-8-with-BOM / UTF-16 on
    # PowerShell 5.1), so decode the raw bytes and take the first variant
    # that parses as JSON.
    cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command",
           "Get-CimInstance -ClassName Win32_OperatingSystem | "
           "Select-Object TotalVisibleMemorySize,FreePhysicalMemory | "
           "ConvertTo-Json -Compress"]
    if not shutil.which(cmd[0]):
        return None
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=15.0)
    except (OSError, ValueError):
        return None
    data = None
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            data = json.loads(proc.stdout.decode(enc))
            break
        except (UnicodeDecodeError, ValueError):
            continue
    if not isinstance(data, dict):
        return None
    total_kb, free_kb = data.get("TotalVisibleMemorySize"), data.get("FreePhysicalMemory")
    if not (isinstance(total_kb, int) and isinstance(free_kb, int) and total_kb > 0):
        return None
    return {"available": _human_kb(free_kb), "total": _human_kb(total_kb),
            "used": _human_kb(max(total_kb - free_kb, 0))}


def report() -> dict:
    gpu = _nvidia() or _amd()
    return {
        "gpu": gpu,
        "ram": _system_ram(),
        "note": None if gpu else (
            "no dedicated GPU memory counters found (integrated GPU with shared RAM?) "
            "\u2014 system RAM shown instead"
        ),
    }
