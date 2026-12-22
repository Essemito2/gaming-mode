# gaming-mode (Hermes plugin)

Pause local inference — [Strata](https://github.com/Niko1221/Strata) or
llama.cpp — to free VRAM for gaming. `/gaming on` blocks new model turns and
unloads the model once the running work finishes — the wait has no
deadline and turns are never interrupted. `/gaming off` unblocks: open sessions continue
on their next message and the model reloads on the first request.

The model-callable `gaming` tool is **read-only** (`status`): on a shared
gateway a model must not be able to block, stop or resume other sessions'
work (catalog review, 2026-12). `on`/`off`/`auto` are user-initiated only —
slash command, dashboard, desktop app.

## Commands

| Command | Effect |
| --- | --- |
| `/gaming on` | Gaming mode ON. New turns for the local model are blocked immediately; the model is unloaded once the running work finishes (the wait has no deadline; turns are never interrupted). |
| `/gaming off` | Gaming mode OFF. Model turns are accepted again; the model reloads on the first request. |
| `/gaming status` | Live snapshot: mode, model statuses, memory, auto-off. |
| `/gaming auto 23:30` | Daily auto-off at 23:30 local time. |
| `/gaming auto off` | Disable the daily auto-off. |

The `gaming` tool exposed to the model is **read-only** — it returns the same
snapshot as `/gaming status` and cannot change the mode.

## What happens to running work

Nothing. `/gaming on` never interrupts a running turn and never touches
another session:

- New model turns are vetoed by the `pre_llm_call` hook (message below) from
  the moment `on` is acknowledged.
- The unload waits for the runtime's own busy flag (Strata `/status`, the
  router's `/slots`) to go idle — with no deadline, because unloading under
  running work would just be undone by its next model call — so a turn
  already in flight finishes before the model leaves VRAM. A request that
  arrives after the unload reloads the model once (self-healing); the
  status note reports the outcome (waiting with elapsed time, VRAM delta,
  or why the unload did not stick).
- No agent is stopped, no session is paused, no message is injected into any
  chat.

A vetoed turn receives:

> ⚡ **Gaming mode is active** — the local model is not loaded, so this turn
> was not processed. VRAM is free for gaming. When you are done, send
> `/gaming off`: open sessions continue on their next message and the model
> reloads on the first request.

On `/gaming off` the mode simply unblocks: conversation state lives on disk,
so open sessions continue where they left off on their next message, and the
model reloads lazily on the first request.

## How it works

- **State lives in the plugin's file-backed state** (`PluginState`), shared by
  the gateway plugin, the dashboard backend and the desktop app, so every
  surface sees the same mode.
- **`on`**: record the staged model list, flip the mode on, then unload in a
  background thread: poll the runtime until its busy flag is idle (no
  deadline — the wait is surfaced in the status note), unload each model,
  verify the VRAM actually freed and report the outcome on the status line:
  confirmed with the VRAM delta, or why not (reloaded by a new request /
  failed). Every step is logged.
- **`pre_llm_call` veto**: while the mode is on, calls aimed at the local
  runtime's models are blocked with the pause message; cloud-model calls pass
  through untouched.
- **`off`**: flip the mode off. The model reloads on the first request —
  native Strata / llama.cpp behaviour, nothing is injected.
- **Daily auto-off**: `auto HH:MM` stores a deadline in plugin state; a timer
  thread flips the mode off at the deadline, and a boot catch-up fires it if
  the deadline elapsed while the gateway was down.
- **Status broadcast**: every real transition fans out to connected Desktop
  clients, so the chip and the settings page stay live.
- **Multi-platform runtime detection**: Strata AppImage instances and Strata
  terminal instances (`runtime/*.ready.json`, `launch/*.json` fallback) are
  detected first; the llama.cpp router (`server.json`) is the fallback.
  `HERMES_GAMING_STRATA_DIR` / `HERMES_GAMING_STRATA_STATE_DIR` override the
  detection roots (tests use them).
- **Credentials & redirects (v0.8.2)**: from the runtime state files only
  host/port/model are read — Strata engine keys are never scraped from them.
  A Strata engine key is used only when declared via
  `HERMES_GAMING_STRATA_API_KEY` (only installs whose API requires auth need
  it; the terminal build is unauthenticated and needs nothing). The
  declaration is read through the active profile's secret scope
  (`agent.secret_scope.get_secret`), so a gateway serving several profiles
  never uses one profile's key for another; the value resolved in the request
  is handed to the background unload worker, which never re-reads it outside
  that context. Undeclared = keyless detection; an engine that demands auth
  then stays undetected rather than the plugin guessing at credentials.
  Authenticated requests never follow redirects, so the key cannot be resent
  to a redirect target. The llama.cpp router endpoint file is Hermes-managed
  and keeps its local key (used only to authenticate with that same loopback
  runtime).

## Dashboard badge (web UI)

The web dashboard shows a minimal **🎮 ON / 🎮 OFF** pill in the
header-right, before the theme/language switchers — the same data
`/gaming status` shows. Hovering (or focusing with the keyboard) opens a
tooltip with the mode start, the VRAM/RAM counters, the loaded model and
its state (in VRAM / unloaded), and the auto-off schedule with the time
left until the next deadline.

- **How it works:** `dashboard/dist/index.js` (a hand-written IIFE, no
  build step) registers a component in the `header-right` shell slot and
  polls `GET /api/plugins/gaming-mode/status` every 5 s. That route
  (`dashboard/plugin_api.py`) is mounted by the dashboard under
  `/api/plugins/<plugin>/` and answers with exactly what
  `gaming/dashboard_status.py` computes from the same persisted state and
  the same `vram.report()` probes the chat command uses — the badge
  always matches `/gaming status`, including the auto-off deadline the
  daily loop fires on.
- **Read-only.** The route only reads state and memory counters. While
  the API is unreachable (plugin disabled, old dashboard build without
  the plugin API) the badge simply does not render — the header stays
  clean, the chat side is unaffected.
- **Labels.** The badge and tooltip use short English technical labels
  (ON/OFF, VRAM, RAM, Model, Auto-off): the chat i18n catalog is
  server-side and does not reach the client.
- **Verification (v0.2.0):** the payload is unit-tested (72 tests,
  `tests/test_dashboard_status.py`); the route and the hover tooltip were
  verified live against the running dashboard (Linux, AMD GPU path).

## Desktop app (plugin SDK)

The desktop app gets a native surface from `desktop/plugin.js` (a single
hand-written ESM file, no build step), loaded through the desktop plugin
system — after a desktop-app restart or rescan it appears under
**Settings → Plugins** as **Gaming Mode** and stays **off until you enable
it** (installed plugins ship opt-in).

- **Status-bar chip** — 🎮 ON / off / … with the mode state. Since v0.7.0
  clicking it **toggles gaming mode** (on ↔ off, same guarded operation the
  page button runs): a single click by default, or a double click if that is
  the setting below — in double-click mode a lone click does nothing (since
  v0.7.1); the page stays reachable from the sidebar entry and ⌘K → *Gaming
  Mode: open settings*.
- **Settings page** — toggle, daily auto-off time, the chip's click behaviour
  (single/double, see below), and the same live status the chat command
  shows: active since, loaded models, memory counters. It polls
  `GET /api/plugins/gaming-mode/status` every 5 s.
- **Chip click behaviour (v0.7.0)** — *Single click toggles* (default) or
  *Double click toggles*, chosen on the settings page. Stored server-side in
  the plugin state (`chip_click`), so the desktop app, the webapp and any
  phone browser all read the same choice from the shared status snapshot;
  the chip shows `…` while a toggle is in flight and raises an error toast
  if the command fails.
- **⌘K palette commands** — open the page, turn on, turn off.
- **Toasts** — every real state transition (chat `/gaming on|off`, palette
  commands, the daily auto-off timer, the boot catch-up) broadcasts a
  `plugin.gaming-mode.state_changed` event from the gateway
  (`broadcast_plugin_event`); the desktop half turns it into a notification
  toast with an *Open settings* action. Replayed events (reconnects) refresh
  the chip silently.
- **Control routes.** The page's toggle, auto-off time and the chip click
  behaviour go through `POST /api/plugins/gaming-mode/command` and `/settings`
  (`dashboard/plugin_api.py`); those routes are mounted by the gateway at
  start, so backend changes need a gateway restart. While the API is
  unreachable the chip and page degrade gracefully — the chat side is
  unaffected.

## Verification status

What the 107 unit tests cover, what has been checked live, and what is not
verified yet. Last full test run: 2026-12-22 (107 tests, all green).

- **Core behaviour**: on/off/status/auto, the `pre_llm_call` veto, busy-drain
  then unload with no force-unload deadline, differentiated outcome notes
  (waiting / confirmed with VRAM delta / unconfirmed / failed / runtime
  gone), unload verification, daily auto-off + boot catch-up, state
  broadcast — unit-tested with a fake state and stub HTTP runtimes.
- **Strata image models**: image-only listings (Strata's hardcoded "loaded"
  feature flag, not residency) are never unload targets and never gate
  activation; Strata gets exactly one engine-wide `/unload` call; the verify
  step ignores image entries; status shows them as "on demand" —
  unit-tested. Field failure 2026-12-16: the second per-model unload call
  answered 409 ("unload failed ... wait=60").
- **Read-only tool**: the model-callable tool refuses on/off/auto and serves
  status only (catalog review, 2026-12) — unit-tested.
- **Strata terminal discovery**: ready-file detection, newest-wins,
  dead-instance fallback, runconfig fallback — unit-tested with hermetic
  state dirs (never the real terminal).
- **Declared-key discovery & redirect safety (v0.8.1)**: the engine key comes
  only from the declared `HERMES_GAMING_STRATA_API_KEY` env — instance-file
  `api_key` fields are ignored (unit-tested: a file key is never read, and an
  undeclared key means keyless detection with fail-closed rejection of an
  auth-requiring engine); authenticated requests refuse redirects (3xx
  surfaces as a runtime error and the redirect target never sees the key) —
  unit-tested with a redirect-target stub that records incoming requests;
  keyless requests keep following redirects, unchanged.
- **Profile-scoped key resolution (v0.8.2)**: the declared key is read through
  the active profile's secret scope (`agent.secret_scope.get_secret`), the
  value resolved in the request context is handed to the background unload
  worker (which never re-resolves the key out of context), and an
  unresolvable read fails closed to keyless — unit-tested with a stubbed
  scope module (scoped read wins over the process env and the instance file,
  unscoped read fails closed, undeclared stays empty, worker hand-off).
  NOT verified live: a real multiplexed gateway serving several profiles
  (this machine runs single-profile — the scoped path is exercised only
  against stubs), and the boot catch-up worker resolving best-effort with no
  request context.
- **Live**: Strata terminal instance detected and probed on this machine;
  a full on→off cycle against a live Strata instance passed a user-run
  live test (reported 2026-12-18), covering the wait-then-unload path
  (wait note with elapsed time, VRAM delta, lifecycle logs) and the
  2026-12-17 field fixes (image-model unload skipped, honest on-toast,
  multi-line status).

## Disclosures

- **Local reads only.** The plugin reads the local runtime's own endpoint
  files — Strata's engine instances (`~/.strata/data/native-instances/*.json`)
  or, for the terminal build, its runtime state
  (`~/.local/state/strata/runtime/*.ready.json`, `launch/*.json`) — host/port/
  model only, never their API keys — and, as the llama.cpp fallback, Hermes'
  managed endpoint file (`runtimes/llamacpp/server.json`), which keeps its
  local key (used only to authenticate with that same loopback runtime).
  Calls go only to that runtime (Strata: `/health`, `/status`, `/v1/models`,
  `POST /unload`; router: `/models`, `/slots`, `/metrics`,
  `POST /models/unload`).
  `status` also probes local GPU/RAM counters best-effort: `nvidia-smi`
  (NVIDIA, Linux/Windows), `rocm-smi` or `/sys/class/drm` (AMD, Linux),
  `free` or `/proc/meminfo` (Linux RAM), `memory_pressure`/`vm_stat`/`sysctl`
  (macOS RAM), and PowerShell `Win32_OperatingSystem` (Windows RAM).
  No network calls to third-party services, no telemetry.
- **Background work.** One in-process daemon thread runs the daily auto-off
  timer; it dies with the gateway. No external processes are spawned.
- **Turn vetoes.** While gaming mode is ON, the `pre_llm_call` hook blocks new
  turns for the local model (the plugin's purpose); calls for other models pass
  through untouched.
- **No injection, no interrupts.** The plugin never injects messages into a
  chat and never stops a running turn (catalog review, 2026-12): `off` and
  auto-off simply unblock, and chats continue on their next message. The
  model-callable tool is read-only (status).

## Requirements

- Hermes Agent ≥ 0.23 with a local model runtime: a running **Strata** engine
  (instance files under `~/.strata/data/native-instances/`) or the `llamacpp`
  local runtime (a `server.json` under your profile's `runtimes/llamacpp/`).
  Strata is detected first; the router is the fallback. No Hermes turn-control
  API is required: the plugin only blocks new turns and waits for the runtime's
  own busy flag (see above).
- Multi-GPU and Windows are supported via the same runtime APIs; memory
  counters in `status` probe best-effort: GPU via `nvidia-smi`
  (Linux/Windows) or `rocm-smi` / `/sys/class/drm` (AMD, Linux), system RAM
  via `free`/`/proc/meminfo` (Linux), `memory_pressure`/`vm_stat` (macOS), or
  PowerShell (Windows). On integrated GPUs — and on AMD on Windows, where no
  VRAM counter exists — system RAM is shown instead.
- Verification status: see [Verification status](#verification-status) —
  what the unit tests cover, what has been verified live, and what is not
  verified yet.

## Install

```bash
hermes plugins install https://github.com/Essemito2/gaming-mode
hermes gateway restart   # or `hermes restart` in the CLI
```

Verify with `/gaming status` (works with the plugin enabled even while OFF —
it's a plain command, no model turn involved).

## Develop

```bash
python3 -m unittest discover -s tests -v
hermes plugins validate .
hermes plugins install .            # local install for testing
```

The core (`gaming/core.py`) has zero Hermes imports: it is tested with a stub
runtime (router or Strata) and a dict-backed state. `gaming/dashboard_status.py`
(the badge payload) is equally hermes-free and covered by
`tests/test_dashboard_status.py`.

## Language (i18n)

All user-facing strings live in `gaming/i18n.py` (English base, by design).
The active language follows the same precedence as Hermes itself:
`HERMES_LANGUAGE` env (per-profile `.env`) > the profile's `display.language`
config > `en`. The language is resolved once per process start, so changing
it takes a `hermes gateway restart`.

All 16 non-English languages Hermes bundles ship with a full catalog —
`af ar de es fr ga hu it ja ko pt ru tr uk zh zh-hant`, every key, no per-key
fallbacks — so setting `display.language` to any of them is enough to get
`/gaming` messages in that language. `en` is the built-in base, no file.
Every catalog was exercised through the real `t()` path for all keys (zero
fallbacks at runtime), and all 16 catalogs were string-by-string reviewed
(2026-12, 19 corrections across ar/ga/hu/ja/zh-hant). The 8 keys added in
v0.3.1 are exercised the same way in every catalog (zero fallbacks) and are
mechanically checked (key coverage + per-key placeholder match); their
string-by-string linguistic review is still pending. `{since}` renders as
an English relative string by design (no i18n framework). Report anything
that reads wrong in a language you use.

Adding a language (e.g. one Hermes bundles later) is **one JSON file** in
`locales/` — no code changes, and a missing key or file falls back to English
per key:

```json
// locales/it.json
{ "off_already": "Modalità gaming già spenta." }
```

See [locales/README.md](locales/README.md) for the full convention.

## Relationship to hermes-gaming-tray

This plugin is the *agent-side* companion of the `hermes-gaming-tray` KDE
plasmoid. The tray gives you the desktop UX (double-click icon, settings,
notifications); the plugin gives you the same workflow from chat and to the
agent itself. They can coexist (the tray keeps its own state), or you can run
the tray only as the status/notify surface and drive everything from chat.

## License

MIT — see [LICENSE](LICENSE). Derived conceptually from `hermes-gaming-tray`
(itself derived from Scriptinator, © tubbadu, GPL-3.0-or-later); no code was
copied from the GPL project, only the workflow.
