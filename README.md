# gaming-mode (Hermes plugin)

Pause local inference — [Strata](https://github.com/Niko1221/Strata) or
[llama.cpp](https://github.com/ggml-org/llama.cpp) — to free VRAM
for gaming, from anywhere you can talk to Hermes (CLI, Telegram, Web UI, TUI).

`/gaming on` blocks new model turns and frees the VRAM, and on Hermes 1.0.0 it
also **stops every running local-model turn — in all chats** — the same hard
interrupt the Stop button uses — pausing in-flight work (not losing it), then
unloads the model. `/gaming off` resumes: open sessions continue where they
left off (conversation state is on disk), the paused work auto-resumes, and
the model reloads lazily on the first request — native runtime behaviour, no
restart.

## Commands

| Command | What it does |
|---|---|
| `/gaming on` | Gaming mode ON. New turns for the local model are blocked immediately; on Hermes 1.0.0 every running local-model turn (all chats) is stopped (paused, resumable — v0.4.0), and the model unloads. |
| `/gaming off` | Gaming mode OFF. Everything resumes; the model reloads on the first request. Paused work auto-resumes: each paused chat gets an injected continue message (v0.3.1). |
| `/gaming status` | Live snapshot: mode, per-model status, GPU/RAM usage, auto-off schedule. |
| `/gaming auto 5:30` | Daily auto-off at 05:30 local time (HH:MM; a bare hour like `5` means 05:00). |
| `/gaming auto` | Show the current auto-off schedule. |
| `/gaming auto off` | Disable auto-off. |

The same operations are available to the agent as a `gaming` tool
(`{"command": "on"|"off"|"status"|"auto", "hour": 0-23, "minute": 0-59}`), so it
can react to "pausa il modello, vado a giocare" without any slash command.

## What happens to running work

**On Hermes 1.0.0 the in-flight turns are stopped, not waited for.** `/gaming on`
sends every running local-model turn (all chats, v0.4.0) the same hard
interrupt the Stop button sends: each agent stops after its current tool call,
the conversation keeps everything up to that point (nothing is lost — state
lives on disk), and the turns are marked paused. The command replies with:

> ⏹ In-flight work was stopped — paused, context preserved. It resumes when you
> send a message in this chat.

Send any message in that chat and the session continues from where it was
interrupted. **On `/gaming off`, the plugin auto-resumes the paused work
(v0.3.1):** it injects a short continue message into each paused session, so
the work picks up without you pinging every chat. A chat you already resumed
by hand is skipped, and without
`plugins.entries.gaming-mode.allow_gateway_injection: true` the auto-resume
degrades to the manual behaviour — the `off` reply lists the paused chats
instead. `status` shows a line for every paused chat.

The stop is deliberately scoped:

- **Only local-model turns** are interrupted — cloud-model turns (no VRAM at
  stake) are left alone. Since v0.4.0 the stop covers *every* chat running on
  the local model, not just the caller's: all of them are recorded as paused
  and auto-resume on `/gaming off`. A starting (pending) turn is not
  interrupted; if a local-model turn is still running when the unload runs,
  the unload waits for it to finish (bounded by a timeout).
- **Agent-side tool calls** (`gaming on` invoked by the LLM) use the same path
  when the dispatch carries the caller's session id — the caller's own
  local-model turn, and the other chats on the local model (v0.4.0), are
  stopped, which is the expected outcome of the agent deciding to free VRAM
  mid-task.
- **Older Hermes** (without the in-process agent-interrupt API) degrades to the
  previous behaviour: the turn ends on its own at the next step, the `pre_llm_call`
  veto blocks the following model call with the pause message below, and the
  unload waits for the busy probe.

On older Hermes — or whenever a turn could not be interrupted — work pauses at
the **turn boundary**: a multi-step agent loop finishes its current step and is
stopped at the next model call with a clear message:

> ⚡ **Gaming mode is active** — the local model is not loaded, so this turn was not
> processed. In-flight work was paused and VRAM is being freed. When you are done
> gaming, send `/gaming off` to resume.

Nothing is lost: conversation state lives on disk, and after `/gaming off` every
open session picks up on its next message. The model is reloaded automatically
on the first request (Strata's lazy reload, or the router supervisor's lazy
path — same lazy path as the tray's auto-off).

## How it works

- A `pre_llm_call` hook vetoes calls that target the local runtime (Strata
  engine or llama.cpp router) while gaming mode is ON. Calls for other models
  (e.g. a cloud provider) pass through untouched.
- **In-flight turn stop (Hermes 1.0.0).** `/gaming on` (and the `gaming` tool)
  find the caller's running agent in the in-process gateway's session map
  (by session key, and by session id as a fallback — the key format is an
  internal detail) and, when its model is one of the local runtime's models,
  request the same hard interrupt the Stop button uses. Since v0.4.0 the same
  stop is then repeated for **every other running local-model turn in all
  chats** (cloud turns are never touched); each stopped session is recorded
  so `off` auto-resumes it. The agent loop then stops after its current tool
  call, marks the turn interrupted (the context is kept, exactly like a Stop
  press), and the unload proceeds. The command is registered with
  `busy_policy="dispatch"` so it runs while a turn is in flight (gateways
  without that option still load it; the command then simply queues until the
  turn ends, as before).
- **Auto-resume (v0.3.1).** Every chat whose local-model turn `on` stopped is
  recorded in persistent state (multi-session; the pre-0.3.1 single-key state
  migrates automatically). On `off`, the plugin injects a short continue user
  message into each still-paused session — the same `ctx.inject_message` path,
  so it requires
  `plugins.entries.gaming-mode.allow_gateway_injection: true`. A session that
  already has a turn running is skipped; a rejected injection only degrades to
  the manual-resume listing. Never fatal.
- Unloading uses each runtime's own HTTP API — Strata's `POST /unload` (with a
  60 s grace: the engine waits out a running request instead of refusing, then
  reloads on the next message) or the router's `POST /models/unload` (the same
  mechanism Hermes' local-runtime supervisor uses) — each with a busy probe
  (`/status` for Strata; `/slots` + `/metrics` with `autoload=false` for the
  router, so reads never re-load the model).
- The daily auto-off runs on an in-process timer (no systemd/cron needed). The
  schedule is stored in plugin state as minutes-of-day (`HH:MM`), so a bare hour
  like `5` and `5:30` both work. The deadline (first occurrence after the mode
  was turned ON) is re-derived on every timer tick, so changing the schedule —
  or turning the mode ON again — while the timer waits is picked up within one
  tick instead of sleeping toward the previous deadline.
- State (`active`, model list, `unloaded`, auto-off schedule) is stored in the
  plugin's persistent state (`ctx.state`), so a gateway restart re-arms
  everything: if gaming mode was ON, the model is unloaded again at startup.
- **Boot catch-up:** if gaming mode was ON and the auto-off that followed the
  `on` has already elapsed (e.g. the PC was off through it), it fires on the
  first gateway start instead of waiting another whole day.
- **Auto-off (no chat notification, v0.4.0):** when the auto-off fires (timer
  tick *or* boot catch-up) the mode simply flips and the model unloads. It
  no longer injects a status command into the chat that sent `/gaming on`
  (removed in v0.4.0: on current gateways that slash dispatch starts a full
  LLM turn that most surfaces do not display). The off is visible in
  `/gaming status` (note + model state), and the paused work auto-resumes
  exactly as on a manual `off`.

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
  shows: active since, loaded models, paused chats, memory counters. It polls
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

What the 117 unit tests cover, what has been checked live, and what is not
verified yet. Last full test run: 2026-12-14 (117 tests,
`python3 -m unittest discover -s tests`).

### Verified live

- **Counters (v0.1.8):** every RAM probe and both amdgpu `/sys/class/drm`
  layouts are unit-tested; the AMD GPU + system RAM combination was verified
  live on an RX 9070 (Linux 7.x).
- **Dashboard badge (v0.2.0):** payload unit-tested; route and hover tooltip
  verified live against the running dashboard (Linux, AMD GPU path).
- **Auto-resume (v0.3.1):** unit-tested (paused-session state, legacy
  single-key migration, resume/skip/denied paths); live-verified on
  2026-12-12 (Hermes 1.0.0): on mid-turn in one chat, off from another,
  paused work resumed; auto-off fired and resumed the paused session.
- **In-flight turn stop (v0.3.0, fixed v0.3.2):** unit-tested against the
  refactored 1.0.0 runner shape (the `_running_agents` attribute is a
  dict-like non-dict view; the stop resolves through
  `_running_agent_items()`); live-verified on 2026-12-12 (Hermes 1.0.0):
  on mid-turn stops the turn, clean unload, off auto-resumes.
- **Strata read paths (v0.5.0):** live-verified on 2026-12-13 (Strata 0.2.30,
  engine 0.1.79 HIP, RX 9070): detection, model listing, busy probe, health.

### Not verified yet

- **Desktop app surface (v0.6.0):** the state broadcast is unit-tested (on/off
  sources, quiet internal flips, broadcast failure non-fatal), but the chip,
  the settings page and the toasts still need a live re-verification on the
  desktop app after the 2026-12-13 rendering fix — a desktop-app restart or
  rescan is required.
- **Chip toggle (v0.7.0, lone-click adjusted v0.7.1):** the `chip_click`
  setting is unit-tested (default, normalisation, corrupt-state fallback,
  JSON payload) and the settings route accepts it; the chip wiring itself
  (single/double-click detection, the busy state, the error toast, the
  page's two buttons, and since v0.7.1 the lone-click-does-nothing rule)
  still needs a live re-verification on the desktop app — v0.7.0's
  `/settings` route change required a gateway restart; v0.7.1 is JS-only,
  so it needs a desktop-app restart or rescan, nothing else.
- **Typing indicator on injected turns:** the auto-resume and catch-up turns
  are plugin-injected, and injected turns currently run without the
  platform's "typing…" indicator. That is a Hermes core bug, not a plugin
  one; the one-line core fix is open upstream
  ([NousResearch/hermes-agent#169168](https://github.com/NousResearch/hermes-agent/pull/169168)).
  Until it is merged and deployed, resumed turns will not show a typing
  indicator in chat.
- **Stop-all-local E2E (v0.4.0):** unit-tested (local/cloud/pending/None
  filtering, detached-key exclusion by session id, interrupt-failure
  non-fatal, refactored runner shape, full on→off auto-resume cycle); the
  live E2E — on with several chats running on the local model, off, all of
  them resumed — is still to be verified.
- **Strata full cycle (v0.5.0):** the complete on→unload→off cycle against
  the live engine is still to be verified (the session's own model cannot be
  unloaded while the agent itself runs on it). The detection,
  newest-instance-wins and stale-key rejection, busy drain, veto cycle and
  router-fallback paths are covered by unit tests against a stub Strata
  engine (real HTTP, in-process).
- **llama.cpp router fallback:** the router path — the Hermes-managed local
  runtime, reached only when no Strata engine is running — is covered by
  unit tests against a stub router (detection, fallback ordering, model
  listing, busy probe, unload), but has not been live-verified against a
  running router since the v0.5.0 Strata rework.
- **GPU/RAM counters on other platforms:** the `nvidia-smi` path, the macOS
  path and the Windows path are not verified live.
- **Boot catch-up after a full power-off:** the start-up injection path was
  observed live on 2026-12-13 (plugin injections admitted at gateway start),
  but the full scenario — the auto-off deadline elapsed while the PC was
  off, the mode flipped and the model unloaded at the first start — is not
  verified end-to-end.
- **i18n review (v0.3.1 keys):** the 8 keys added in v0.3.1 are exercised in
  every catalog with zero runtime fallbacks and are mechanically checked
  (key coverage + per-key placeholder match); their string-by-string
  linguistic review is still pending. The 16 catalogs from 2026-12 were
  reviewed (19 corrections across ar/ga/hu/ja/zh-hant).

## Disclosures

- **Local reads only.** The plugin reads the local runtime's own endpoint
  files — Strata's engine instances (`~/.strata/data/native-instances/*.json`)
  or Hermes' managed llama.cpp endpoint file (`runtimes/llamacpp/server.json`)
  — including their local API keys, which are used only to authenticate with
  that same loopback runtime, and calls only that runtime (Strata: `/health`,
  `/status`, `/v1/models`, `POST /unload`; router: `/models`, `/slots`,
  `/metrics`, `POST /models/unload`).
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
- **Auto-resume injection** (`off`, auto-off, boot catch-up) injects a
  continue user message into each paused chat through the gateway's
  `inject_message` — no model load, no LLM turn. It requires
  `plugins.entries.gaming-mode.allow_gateway_injection: true` in
  `~/.hermes/config.yaml`; without it the off still fires and the `off` reply
  lists the paused chats instead. (The v0.1.4 auto-off status notification —
  a `/gaming status` slash dispatch — was removed in v0.4.0; see "How it
  works".)

## Requirements

- Hermes Agent ≥ 0.23 with a local model runtime: a running **Strata** engine
  (instance files under `~/.strata/data/native-instances/`) or the `llamacpp`
  local runtime (a `server.json` under your profile's `runtimes/llamacpp/`).
  Strata is detected first; the router is the fallback. The in-flight turn stop
  needs Hermes 1.0.0 (in-process agent-interrupt API); on older versions the
  plugin falls back to pausing at the turn boundary (see above).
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
