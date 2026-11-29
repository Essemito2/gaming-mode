"""Minimal llama.cpp router client (stdlib only).

The endpoints mirror what Hermes' own local-runtime supervisor uses, so the
plugin depends on nothing but the HTTP API the runtime already exposes:

    GET  /models                       staged models + status
    GET  /slots?model=..&autoload=false   per-slot is_processing (400 = not loaded)
    GET  /metrics?model=..&autoload=false  llamacpp:requests_processing
    POST /models/unload  {"model": id}  frees VRAM (can take a while for big models)

``autoload=false`` matters: without it, a status read that names an unloaded
model would make the router load it straight back.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import quote
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class RouterError(Exception):
    """The router is unreachable or answered an error."""


def hermes_home_candidates() -> list[Path]:
    """Profile home first, then the base ~/.hermes (runtimes may live there)."""
    cands: list[Path] = []
    try:
        from hermes_constants import get_hermes_home  # published plugin API

        cands.append(Path(get_hermes_home()))
    except Exception:  # pragma: no cover - hermes_constants is always present in Hermes
        pass
    cands.append(Path.home() / ".hermes")
    seen, out = set(), []
    for c in cands:
        try:
            cp = Path(c).expanduser().resolve()
        except Exception:
            continue
        if cp not in seen:
            seen.add(cp)
            out.append(cp)
    return out


def server_info(path: str | os.PathLike | None = None) -> dict | None:
    """Return ``{base, key, pid}`` for the local llama.cpp router, or None."""
    if path:
        paths = [Path(path)]
    else:
        paths = [h / "runtimes" / "llamacpp" / "server.json" for h in hermes_home_candidates()]
    for p in paths:
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        base = str(data.get("base_url") or "").rstrip("/")
        if base.endswith("/v1"):
            base = base[: -len("/v1")]
        if not base:
            continue
        return {"base": base, "key": data.get("api_key") or "", "pid": int(data.get("pid") or 0)}
    return None


def _http(info: dict, method: str, path: str, body: dict | None = None,
          timeout: float = 30.0, raw: bool = False):
    url = info["base"] + path
    headers = {}
    if info["key"]:
        headers["Authorization"] = "Bearer " + info["key"]
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
    except HTTPError as e:
        raise RouterError(f"HTTP {e.code} for {method} {path}") from e
    except (URLError, OSError) as e:
        raise RouterError(f"cannot reach router at {info['base']}: {e}") from e
    if raw:
        return text
    try:
        return json.loads(text)
    except ValueError:
        return {"raw": text}


def child_query(model_id: str) -> str:
    """Status read that must NOT trigger autoload (same contract as the supervisor)."""
    return f"model={quote(str(model_id))}&autoload=false"


RESIDENT = ("loaded", "ready")


def list_models(info: dict) -> list:
    return _http(info, "GET", "/models").get("data", [])


def model_status(m: dict) -> str | None:
    return (m.get("status") or {}).get("value")


def models_by_status(info: dict) -> dict:
    """{model_id: status_value} for every staged model."""
    return {m["id"]: model_status(m) for m in list_models(info) if m.get("id")}


def is_busy(info: dict, model_ids: list | None = None) -> bool:
    """True if a loaded model is processing a request.

    Mirrors the supervisor's tri-state idle probe, collapsed to bool: a failed
    probe is treated as *not busy* here (worst case we unload one request early
    into "unloading" and the verify loop waits it out; never the other way).
    """
    try:
        loaded = [m["id"] for m in list_models(info) if model_status(m) in (*RESIDENT, "sleeping")]
    except RouterError:
        return False
    if model_ids is not None:
        loaded = [m for m in loaded if m in model_ids]
    for mid in loaded:
        q = child_query(mid)
        try:
            slots = _http(info, "GET", f"/slots?{q}").get("data", [])
            if any(isinstance(s, dict) and s.get("is_processing") for s in slots):
                return True
        except RouterError as e:
            if "400" not in str(e):
                raise  # 400 == model not loaded == idle
        try:
            text = _http(info, "GET", f"/metrics?{q}", raw=True)
            for line in text.splitlines():
                if line.startswith("llamacpp:requests_processing"):
                    try:
                        if float(line.split()[-1]) != 0.0:
                            return True
                    except (IndexError, ValueError):
                        pass
        except RouterError:
            pass
    return False


def unload(info: dict, model_id: str, timeout: float = 120.0) -> None:
    """Ask the router to free the model's VRAM. May take a while (large models)."""
    _http(info, "POST", "/models/unload", body={"model": model_id}, timeout=timeout)


def pid_alive(pid: int) -> bool:
    """Portable liveness probe. NOTE: on Windows os.kill(pid, 0) terminates the
    process, so never use it as a probe there."""
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if h:
                ctypes.windll.kernel32.CloseHandle(h)
                return True
            return False
        except Exception:
            return True  # unknown -> assume alive (optimistic, like the supervisor)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
