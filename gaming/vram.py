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
