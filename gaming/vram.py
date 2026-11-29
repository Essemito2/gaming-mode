"""Best-effort GPU/RAM usage snapshot for ``gaming status``.

Every probe is optional: missing tooling is reported, never fatal. The model
status from the router (loaded/unloaded) is the primary, platform-proof
indicator of VRAM state; these counters are the friendly extra.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path


def _run(cmd: list[str], timeout: float = 5.0) -> str:
    if not all(shutil.which(c) for c in cmd):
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


def _amd() -> dict | None:
    out = _run(["rocm-smi", "--showmeminfo", "vram"])
    total = re.search(r"VRAM Total Memory:\s*(\d+)\s*MB", out)
    used = re.search(r"VRAM Total Used Memory:\s*(\d+)\s*MB", out)
    if total and used:
        return {"vendor": "AMD", "name": "AMD GPU",
                "used_mb": int(used.group(1)), "total_mb": int(total.group(1))}
    drm = Path("/sys/class/drm")
    if drm.is_dir():
        for card in sorted(drm.glob("card*")):
            used_f, total_f = card / "mem_info_vram_used", card / "mem_info_vram_total"
            try:
                if used_f.is_file() and total_f.is_file():
                    total_kb = int(total_f.read_text().strip())
                    if total_kb > 0:
                        return {"vendor": "AMD", "name": card.name,
                                "used_mb": int(used_f.read_text().strip()) // 1024,
                                "total_mb": total_kb // 1024}
            except (OSError, ValueError):
                continue
    return None


def _system_ram() -> dict | None:
    out = _run(["free", "-h"])
    for line in out.splitlines():
        if line.startswith("Mem:"):
            parts = line.split()
            if len(parts) >= 7:
                return {"available": parts[6], "total": parts[1], "used": parts[2]}
    if shutil.which("vm_stat"):  # macOS
        page_out = _run(["vm_stat"])
        m = re.search(r"Pages free:\s*(\d+)", page_out)
        if m:
            total_b = _run(["sysctl", "-n", "hw.memsize"]).strip()
            return {
                "available": f"{int(m.group(1)) * 4096 // (1024 * 1024)} MiB",
                "total": f"{int(total_b) // (1024 * 1024)} MiB" if total_b.isdigit() else "n/a",
                "used": "n/a",
            }
    return None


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
