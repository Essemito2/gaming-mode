"""Local model runtime client (stdlib only): Strata or the llama.cpp router.

Two runtimes are supported; :func:`server_info` detects a running **Strata**
engine first and falls back to the Hermes-managed **llama.cpp router**.

Strata — engine instance files ``~/.strata/data/native-instances/*.json``
(``{host, port, api_key, model_name, ...}``; the newest mtime is the live
instance — Strata rewrites the file and restarts the engine on every settings
change). Only host/port/model are read from those files: the engine API key
is NEVER scraped from them — it comes from the user-declared
``HERMES_GAMING_STRATA_API_KEY`` env var (:func:`strata_api_key`). The
**terminal** build keeps no such file: it marks a live instance
with ``~/.local/state/strata/runtime/*.ready.json`` (``{bound_host,
bound_port, api_url, model_id, ...}``), with the ``launch/*.json`` run configs
as the host/port fallback (``HERMES_GAMING_STRATA_STATE_DIR`` overrides that
dir); its API is unauthenticated, so no key needs declaring. ``base`` =
``http://host:port``:

    GET  /health                  liveness + load state (no auth needed)
    GET  /status                  {"busy": bool, "queued": int, ...} (Bearer key)
    GET  /v1/models               listed models + status.value ("loaded"/"unloaded")
    POST /unload?wait=<s>         frees VRAM; the engine waits out a running
                                  request up to <s> instead of answering busy;
                                  409 = still busy. Needs the Bearer key and a
                                  JSON body (the engine's CSRF guard requires
                                  the content type). Unloading keeps the spawn
                                  config: the model reloads on the next request.

    Authenticated requests (Bearer key) never follow redirects: following
    would resend the key to the redirect target, so a 3xx is refused and
    surfaced as an error instead.

llama.cpp router — ``runtimes/llamacpp/server.json``. The endpoints mirror
what Hermes' own local-runtime supervisor uses:

    GET  /models                       staged models + status
    GET  /slots?model=..&autoload=false   per-slot is_processing (400 = not loaded)
    GET  /metrics?model=..&autoload=false  llamacpp:requests_processing
    POST /models/unload  {"model": id}  frees VRAM (can take a while for big models)

``autoload=false`` matters (router): without it, a status read that names an
unloaded model would make the router load it straight back.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from urllib.parse import quote
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen, build_opener, HTTPRedirectHandler

log = logging.getLogger("gaming_mode")


class RouterError(Exception):
    """The runtime is unreachable or answered an error.

    Name kept for backwards compatibility — it covers both runtimes.
    ``code`` carries the HTTP status when the runtime answered one (None for
    connection problems), so callers can tell a 409-busy apart.
    """

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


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


# ---------------- Strata ----------------

def strata_instances_dir() -> Path:
    """Where Strata keeps its engine instance files. ``HERMES_GAMING_STRATA_DIR``
    overrides it (tests point this at a fixture directory)."""
    env = os.environ.get("HERMES_GAMING_STRATA_DIR")
    if env:
        return Path(env)
    return Path.home() / ".strata" / "data" / "native-instances"


def strata_api_key() -> str:
    """The Strata engine API key, ONLY as declared by the user through the
    ``HERMES_GAMING_STRATA_API_KEY`` environment variable (e.g. in the
    profile's .env). Engine keys are never scraped from Strata's own instance
    files — those are read for host/port/model discovery only. Unset (the
    common case: the terminal build's API is unauthenticated) means keyless
    probing; an engine that demands auth then stays undetected rather than
    the plugin guessing at credentials.

    Resolution is profile-aware (catalog review, 2026-12-22): when Hermes is
    importable the key is read through ``agent.secret_scope.get_secret``, so
    a gateway serving several profiles resolves the ACTIVE profile's
    declaration instead of whichever profile happens to own the process
    environment. Callers inside a request (command/dashboard) context get the
    scoped value; a read that cannot resolve (no profile scope bound while
    multiplexing is on) fails closed to keyless — the same semantics as an
    unset declaration. Without Hermes (standalone tests) the process env is
    the only source, exactly as before."""
    try:
        from agent.secret_scope import get_secret
    except ImportError:
        return os.environ.get("HERMES_GAMING_STRATA_API_KEY", "")
    try:
        val = get_secret("HERMES_GAMING_STRATA_API_KEY", "")
    except Exception:
        log.debug("gaming-mode: Strata key not resolvable in this context "
                  "(no profile scope bound); failing closed to keyless",
                  exc_info=True)
        return ""
    return val or ""


def _strata_candidates(api_key: str | None = None) -> list[dict]:
    """Strata instance files as runtime infos, newest first — host/port/model
    only, never credentials (Strata rewrites the file and restarts the engine
    on every settings change, so the newest mtime is the live instance). The
    engine key is the user-declared :func:`strata_api_key`; a wrong or absent
    declaration gets a 401 on /status and :func:`_strata_probe` rejects the
    candidate. Callers that resolved the key inside a bound-profile context
    (the command/dashboard request, catalog review 2026-12-22) pass it as
    ``api_key`` so a background worker never re-resolves the key outside that
    context; ``None`` resolves it here."""
    key = strata_api_key() if api_key is None else api_key
    try:
        files = sorted(strata_instances_dir().glob("*.json"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return []
    out = []
    for p in files:
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        try:
            port = int(data.get("port") or 0)
        except (TypeError, ValueError):
            continue
        if not port:
            continue
        host = str(data.get("host") or "127.0.0.1")
        out.append({"base": f"http://{host}:{port}",
                    "key": key,
                    "pid": 0,
                    "runtime": "strata",
                    "model": data.get("model_name") or "",
                    "instance": p.name})
    return out


def strata_terminal_state_dir() -> Path:
    """Where the *terminal* Strata build keeps its runtime state. On Linux that
    is the XDG state dir ``~/.local/state/strata``. ``HERMES_GAMING_STRATA_STATE_DIR``
    overrides it (tests point this at a fixture directory). The AppImage build
    instead writes engine instance files under ``~/.strata/data/native-instances``
    (:func:`strata_instances_dir`); the terminal build keeps no such file, so
    without this source a terminal install is invisible to the plugin."""
    env = os.environ.get("HERMES_GAMING_STRATA_STATE_DIR")
    if env:
        return Path(env)
    return Path.home() / ".local" / "state" / "strata"


def _strata_terminal_candidates() -> list[dict]:
    """Terminal-Strata instances as runtime infos, newest first.

    The terminal build marks a live instance with ``runtime/*.ready.json``
    (``{bound_host, bound_port, api_url, model_id, ...}``) — the analogue of the
    AppImage engine instance file. With no ready file, the ``launch/*.json`` run
    configs (``{host, port, model_name, ...}``) still carry the authoritative
    host/port. ``*.choices.json`` / ``*.bak*`` siblings are not run configs and
    are skipped. The terminal HTTP API is unauthenticated (``/health`` reports
    ``api_key: false``), so ``key`` is "".
    """
    state = strata_terminal_state_dir()
    out: list[dict] = []
    seen: set[str] = set()

    def _add(base: str, model: str, instance: str) -> None:
        if base not in seen:
            seen.add(base)
            out.append({"base": base, "key": "", "pid": 0,
                        "runtime": "strata", "model": model,
                        "instance": instance})

    def _entries(subdir: str, pattern: str):
        try:
            return sorted((state / subdir).glob(pattern),
                          key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            return []

    # 1) ready files — the authoritative "this instance is up" marker.
    for p in _entries("runtime", "*.ready.json"):
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        host = str(data.get("bound_host") or "").strip()
        try:
            port = int(data.get("bound_port") or 0)
        except (TypeError, ValueError):
            port = 0
        if not host or not port:
            # fall back to parsing api_url ("http://host:port")
            api_url = str(data.get("api_url") or "").strip()
            if api_url.startswith("http://"):
                hostport = api_url[len("http://"):].partition("/")[0]
                if ":" in hostport:
                    host, _, pp = hostport.partition(":")
                    try:
                        port = int(pp)
                    except ValueError:
                        port = 0
                elif hostport:
                    host, port = hostport, 80
        if not host or not port:
            continue
        _add(f"http://{host}:{port}", str(data.get("model_id") or ""), p.name)

    # 2) run configs — host/port/model even before a ready file lands.
    for p in _entries("launch", "*.json"):
        if p.name.endswith(".choices.json") or ".bak" in p.name:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        host = str(data.get("host") or "").strip()
        try:
            port = int(data.get("port") or 0)
        except (TypeError, ValueError):
            continue
        if not host or not port:
            continue
        _add(f"http://{host}:{port}", str(data.get("model_name") or ""), p.name)
    return out


class _RefuseRedirects(HTTPRedirectHandler):
    """Refuse redirects instead of following them on authenticated requests:
    following would resend the Authorization header — and with it the engine
    key — to the redirect target. Per urllib's own contract for
    ``redirect_request``, raising HTTPError stops the chain for every handler."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, msg, headers, fp)


_AUTHED_OPENER = None


def _authed_opener():
    """Opener for authenticated requests: redirects refused (surfaced as
    HTTPError 3xx), everything else as the default opener. Built lazily, then
    cached; keyless callers keep using plain :func:`urlopen`."""
    global _AUTHED_OPENER
    if _AUTHED_OPENER is None:
        _AUTHED_OPENER = build_opener(_RefuseRedirects())
    return _AUTHED_OPENER


def _strata_probe(c: dict) -> bool:
    """True if the engine at ``c`` is up and its declared key is accepted.

    /health needs no auth; a definitive 401 on /status means the declared key
    is wrong (or the engine wants none and one was declared anyway) and
    rejects the candidate — any other /status result (engine starting, model
    unloaded, unreachable, a refused redirect) keeps it: health already proved
    the process is up. Authenticated /status calls refuse redirects."""
    try:
        with urlopen(Request(c["base"] + "/health"), timeout=2.5) as r:
            if r.status != 200:
                return False
    except (HTTPError, URLError, OSError):
        return False
    headers = {"Authorization": "Bearer " + c["key"]} if c["key"] else {}
    open_fn = _authed_opener().open if c["key"] else urlopen
    try:
        with open_fn(Request(c["base"] + "/status", headers=headers), timeout=3.0) as r:
            return r.status == 200
    except HTTPError as e:
        return e.code != 401
    except (URLError, OSError):
        return True


def strata_info(api_key: str | None = None) -> dict | None:
    """Detect a running Strata engine, or None.

    Both Strata builds are probed: the AppImage engine instance files and the
    terminal build's runtime state dir; the first live candidate wins.
    ``api_key`` is an already-resolved engine key (resolved in the active
    profile's context); ``None`` resolves it here via :func:`strata_api_key`.
    """
    for c in _strata_candidates(api_key) + _strata_terminal_candidates():
        if _strata_probe(c):
            return c
    return None


# ---------------- discovery ----------------

def _router_server_info(path: str | os.PathLike | None = None) -> dict | None:
    """Return ``{base, key, pid, runtime}`` for the llama.cpp router, or None."""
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
        return {"base": base, "key": data.get("api_key") or "",
                "pid": int(data.get("pid") or 0), "runtime": "llamacpp"}
    return None


def server_info(path: str | os.PathLike | None = None,
               api_key: str | None = None) -> dict | None:
    """Return ``{base, key, pid, runtime}`` for the local model runtime — a
    running Strata engine first, then the llama.cpp router — or None.
    ``api_key`` is an already-resolved Strata engine key (resolved in the
    active profile's context by the caller); ``None`` resolves it here."""
    return strata_info(api_key) or _router_server_info(path)


# ---------------- HTTP ----------------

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
    open_fn = _authed_opener().open if info["key"] else urlopen
    try:
        with open_fn(req, timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
    except HTTPError as e:
        raise RouterError(f"HTTP {e.code} for {method} {path}", code=e.code) from e
    except (URLError, OSError) as e:
        raise RouterError(f"cannot reach runtime at {info['base']}: {e}") from e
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


# ---------------- operations ----------------

def list_models(info: dict) -> list:
    """Listed models. Strata: /v1/models (Bearer key); router: /models."""
    path = "/v1/models" if info.get("runtime") == "strata" else "/models"
    return _http(info, "GET", path).get("data", [])


def model_status(m: dict) -> str | None:
    return (m.get("status") or {}).get("value")


def models_by_status(info: dict) -> dict:
    """{model_id: status_value} for every listed model."""
    return {m["id"]: model_status(m) for m in list_models(info) if m.get("id")}


def is_image_model(m: dict | None) -> bool:
    """True for image-generator listings, not resident chat engines.

    Strata lists its image model in ``/v1/models`` with a hardcoded
    ``status: "loaded"`` whenever image generation is configured — a feature
    flag, not residency (the weights are loaded by a separate process per
    request and freed when it exits). The field to trust is the output
    modality: image-only entries are never unload targets and never count as
    "resident" for gaming mode.
    """
    if not isinstance(m, dict):
        return False
    arch = m.get("architecture")
    mods = arch.get("output_modalities") if isinstance(arch, dict) else None
    if not isinstance(mods, (list, tuple)) or not mods:
        return False
    return all(str(x).lower() == "image" for x in mods)


def unload_targets(info: dict, model_ids: list) -> list:
    """Model ids the unload worker should ask the runtime to free.

    Strata's ``/unload`` is engine-wide — the request body carries no model
    id, one call frees the whole engine, and a second call while a new
    request has reloaded it answers 409 (the 2026-12-16 field failure:
    "unload failed ... wait=60" aimed at the image model). So Strata gets
    exactly one target: the first non-image model. Image-only listings are
    never targets on either runtime. The llama.cpp router unloads per model,
    so every configured id stays a target there.
    """
    ids = [m for m in (model_ids or []) if m]
    if info.get("runtime") != "strata":
        return ids
    try:
        image_ids = {m.get("id") for m in list_models(info) if is_image_model(m)}
    except RouterError:
        image_ids = set()
    return [m for m in ids if m not in image_ids][:1]


def is_busy(info: dict, model_ids: list | None = None) -> bool:
    """True if the runtime is processing a request.

    Strata: its own ``/status`` (``busy`` / ``queued``). Router: mirrors the
    supervisor's tri-state idle probe, collapsed to bool. A failed probe is
    treated as *not busy* (worst case we unload one request early into
    "unloading" and the verify loop waits it out; never the other way).
    """
    if info.get("runtime") == "strata":
        try:
            st = _http(info, "GET", "/status", timeout=5.0)
        except RouterError:
            return False
        if not isinstance(st, dict):
            return False
        queued = st.get("queued")
        return bool(st.get("busy")) or (isinstance(queued, (int, float)) and queued > 0)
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
    """Ask the runtime to free the model's VRAM. May take a while (large models).

    Strata: ``POST /unload?wait=60`` — the engine waits out a running request
    (up to 60 s) instead of answering busy, then unloads; 409 = still busy.
    The JSON body satisfies the engine's CSRF guard. Unloading keeps the spawn
    config, so the model reloads on the next request. Router: the same
    ``POST /models/unload`` Hermes' local-runtime supervisor uses.
    """
    if info.get("runtime") == "strata":
        _http(info, "POST", "/unload?wait=60", body={}, timeout=max(timeout, 90.0))
        return
    _http(info, "POST", "/models/unload", body={"model": model_id}, timeout=timeout)


def server_alive(info: dict) -> bool:
    """Runtime liveness. Strata: the engine answers /health while up (any HTTP
    response counts — a degraded engine is still a running process). Router:
    pid check (the supervisor restarts it)."""
    if info.get("runtime") == "strata":
        try:
            with urlopen(Request(info["base"] + "/health"), timeout=2.5) as r:
                return True
        except HTTPError:
            return True
        except (URLError, OSError):
            return False
    return pid_alive(info.get("pid") or 0)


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