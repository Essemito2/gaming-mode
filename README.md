# gaming-mode (Hermes plugin)

Pause local [llama.cpp](https://github.com/ggml-org/llama.cpp) inference to free VRAM
for gaming — from anywhere you can talk to Hermes (CLI, Telegram, Web UI, TUI).

`/gaming on` blocks new model turns, waits for in-flight work to drain, unloads the
model so the VRAM is actually freed, and confirms it. `/gaming off` resumes: open
sessions continue where they left off (conversation state is on disk) and the model
reloads lazily on the first request — native runtime behaviour, no restart.

## Commands

| Command | What it does |
|---|---|
| `/gaming on` | Gaming mode ON. New turns for the local model are blocked immediately; the model unloads after in-flight work finishes. |
| `/gaming off` | Gaming mode OFF. Everything resumes; the model reloads on the first request. |
| `/gaming status` | Live snapshot: mode, per-model status, GPU/RAM usage, auto-off schedule. |
| `/gaming auto 5:30` | Daily auto-off at 05:30 local time (HH:MM; a bare hour like `5` means 05:00). |
| `/gaming auto` | Show the current auto-off schedule. |
| `/gaming auto off` | Disable auto-off. |

The same operations are available to the agent as a `gaming` tool
(`{"command": "on"|"off"|"status"|"auto", "hour": 0-23, "minute": 0-59}`), so it
can react to "pausa il modello, vado a giocare" without any slash command.

## What happens to running work

Work pauses at the **turn boundary**: a multi-step agent loop finishes its current
step and is stopped at the next model call with a clear message:

> ⚡ **Gaming mode is active** — the local model is not loaded, so this turn was not
> processed. In-flight work was paused and VRAM is being freed. When you are done
> gaming, send `/gaming off` to resume.

Nothing is lost: conversation state lives on disk, and after `/gaming off` every
open session picks up on its next message. The model is reloaded automatically by
the runtime supervisor on the first request (same lazy path as the tray's auto-off).

## How it works

- A `pre_llm_call` hook vetoes calls that target a model staged on the local
  llama.cpp router while gaming mode is ON. Calls for other models (e.g. a cloud
  provider) pass through untouched.
- Unloading uses the router's own HTTP API (`POST /models/unload`) — the same
  mechanism Hermes' local-runtime supervisor uses — with a busy probe
  (`/slots` + `/metrics`, `autoload=false` so reads never re-load the model).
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
- **Auto-off notification:** when the auto-off fires (timer tick *or* boot
  catch-up), the status command is injected into the chat that sent
  `/gaming on`. It is a plain slash dispatch: no LLM turn, no model load.
  Requires `plugins.entries.gaming-mode.allow_gateway_injection: true` in
  `~/.hermes/config.yaml`; without a registered chat, or if the injection is
  rejected, the off still happens and the event is only logged.
  > **Warning — terminal surfaces:** if that chat lives in a terminal (classic
  > CLI `hermes` or `hermes tui`), the notification will not show up. The
  > gateway does deliver it to the session, but a terminal client sitting idle
  > at the prompt does not render a response to a turn it did not start (Hermes
  > core client behaviour, not a plugin bug). The auto-off itself still fires
  > and the state flips correctly — only the message is invisible. Send
  > `/gaming on` from Telegram or the Web UI to receive the notification there.

## Disclosures

- **Local reads only.** The plugin reads Hermes' managed llama.cpp endpoint
  file (`runtimes/llamacpp/server.json`) — including its local API key, which
  is used only to authenticate with that same loopback router — and calls only
  that router (`/models`, `/slots`, `/metrics`, `POST /models/unload`).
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
- **Auto-off notification** is a plain slash dispatch (`/gaming status`) into
  the chat that sent `/gaming on` — no LLM turn, no model load. It requires
  `plugins.entries.gaming-mode.allow_gateway_injection: true` in
  `~/.hermes/config.yaml`; without it the off still fires, log-only. It is not
  visible from terminal surfaces (CLI/TUI) — see the warning in
  "How it works".

## Requirements

- Hermes Agent ≥ 0.23 with the `llamacpp` local runtime (a `server.json` must
  exist under your profile's `runtimes/llamacpp/`).
- Multi-GPU and Windows are supported via the same router API; memory
  counters in `status` probe best-effort: GPU via `nvidia-smi`
  (Linux/Windows) or `rocm-smi` / `/sys/class/drm` (AMD, Linux), system RAM
  via `free`/`/proc/meminfo` (Linux), `memory_pressure`/`vm_stat` (macOS), or
  PowerShell (Windows). On integrated GPUs — and on AMD on Windows, where no
  VRAM counter exists — system RAM is shown instead.
- Counter verification status (v0.1.8): every RAM probe and both amdgpu
  `/sys/class/drm` layouts are unit-tested; the AMD GPU + system RAM
  combination was verified live on an RX 9070 (Linux 7.x). Not yet verified
  live: the `nvidia-smi` path, the macOS path, and the Windows path.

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
router and a dict-backed state.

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
(2026-12, 19 corrections across ar/ga/hu/ja/zh-hant). `{since}` renders as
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
