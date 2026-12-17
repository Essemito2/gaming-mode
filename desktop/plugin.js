/**
 * gaming-mode — desktop UI half (Desktop Plugin SDK).
 *
 * A status-bar chip + a settings page, live against the plugin's own backend
 * (dashboard/plugin_api.py) through the namespaced REST door (ctx.rest). Plain
 * ESM, no build step: the runtime loader hot-reloads this file.
 *
 * The backend runs in the gateway process, so "Turn on / Turn off" drive the
 * real operations (block new model turns, unload the model once the runtime is
 * idle — running turns finish on their own). Auto-off is edited here too and
 * picked up by the plugin's own timer.
 *
 * Since v0.7.0 the status-bar chip itself toggles the mode: one click (or a
 * double click, per the "Status-bar chip" setting on the page — stored in the
 * plugin state, so every device reads the same choice) flips between on and
 * off; in double-click mode a lone click does nothing (since v0.7.1).
 */
import { jsx, jsxs } from 'react/jsx-runtime'
import { useEffect, useState } from 'react'
import {
  atom,
  Button,
  host,
  PALETTE_AREA,
  ROUTES_AREA,
  SIDEBAR_NAV_AREA,
  STATUSBAR_AREAS,
  useValue,
} from '@hermes/plugin-sdk'

const PLUGIN_ID = 'gaming-mode'
const PAGE = '/gaming-mode'
const POLL_MS = 5000

// Toast copy for every backend state transition (v0.6.0). The backend
// broadcasts `plugin.<id>.state_changed` with a `source` naming the trigger
// (chat command / palette-button = "on"|"off", auto-off timer, boot
// catch-up); one listener maps it to a toast, so no trigger is missed and
// none double-fires. In-app toasts only — no OS notification, by choice.
const TOASTS = {
  on: {
    kind: 'info',
    accentColor: '#e3b341',
    title: 'Gaming Mode on',
    message: 'New turns are blocked — models unload once the running work finishes.',
  },
  off: {
    kind: 'success',
    title: 'Gaming Mode off',
    message: 'Local models active again.',
  },
  auto_off: {
    kind: 'info',
    title: 'Gaming Mode auto-off',
    message: 'Daily auto-off fired — gaming mode is off.',
  },
  auto_off_catchup: {
    kind: 'info',
    title: 'Gaming Mode auto-off',
    message: 'Missed auto-off fired at boot — gaming mode is off.',
  },
}

// One shared live snapshot: a single poller (started in register) feeds the
// chip and the page, so we never hammer the backend with duplicate timers.
const $status = atom(null)
let _ctx = null

function refreshStatus() {
  if (!_ctx) return
  _ctx
    .rest('/status')
    .then((snap) => {
      $status.set(snap || null)
    })
    .catch(() => {
      /* keep the last good snapshot; the chip just stops updating */
    })
}

async function runCommand(op) {
  if (!_ctx) return { success: false, error: 'not ready' }
  try {
    const res = await _ctx.rest('/command', { method: 'POST', body: { op } })
    refreshStatus()
    return res || {}
  } catch (err) {
    return { success: false, error: String((err && err.message) || err) }
  }
}

async function saveAutoOff(value) {
  if (!_ctx) return { success: false, error: 'not ready' }
  try {
    const res = await _ctx.rest('/settings', { method: 'POST', body: { auto_off: value } })
    refreshStatus()
    return res || {}
  } catch (err) {
    return { success: false, error: String((err && err.message) || err) }
  }
}

// v0.7.0: the chip's toggle trigger ("single" | "double"), persisted server-
// side in the plugin state so the desktop app, the webapp and any phone
// browser all read the same choice from the shared status snapshot.
async function saveChipClick(value) {
  if (!_ctx) return { success: false, error: 'not ready' }
  try {
    const res = await _ctx.rest('/settings', { method: 'POST', body: { chip_click: value } })
    refreshStatus()
    return res || {}
  } catch (err) {
    return { success: false, error: String((err && err.message) || err) }
  }
}

// --------------------------------------------------------------------------
// Status-bar chip
// --------------------------------------------------------------------------
// Double-click detection (v0.7.0): module-level because the chip is a single
// instance; the pending-single-click timer is cleared on dispose.
let _dblTimer = null
const DBL_WINDOW_MS = 320

function GamingChip() {
  const status = useValue($status)
  const [busy, setBusy] = useState(false)
  const loaded = !!status
  const active = !!(status && status.active)
  const models = (status && status.models) || []
  const mode = (status && status.chip_click) === 'double' ? 'double' : 'single'
  const label = busy || !loaded ? '…' : active ? 'ON' : 'off'
  const stateLine = active
    ? 'Gaming Mode ON — ' + (status.unloaded ? 'models unloaded' : 'waiting to unload models') +
      (models.length ? ': ' + models.join(', ') : '')
    : 'Gaming Mode off — local models active'
  const actionLine = !loaded
    ? 'Waiting for the gateway…'
    : mode === 'double'
      ? `Double-click to turn ${active ? 'off' : 'on'}`
      : `Click to turn ${active ? 'off' : 'on'}`
  const tip = stateLine + '\n' + actionLine

  async function toggle() {
    if (busy || !loaded) return
    setBusy(true)
    const res = await runCommand(active ? 'off' : 'on')
    setBusy(false)
    if (res && res.success === false) {
      // The state-change toast only fires on a real transition; a failed
      // command gets its own feedback (the chip has no room for text).
      host.notify({
        kind: 'error',
        icon: 'game',
        title: 'Gaming Mode',
        message: 'Could not run the command: ' + ((res && res.error) || 'unknown error'),
      })
    }
  }

  function onClick() {
    if (busy || !loaded) return
    if (mode === 'double') {
      if (_dblTimer) {
        // Second click inside the window: cancel the pending lone-click
        // wait and toggle instead.
        clearTimeout(_dblTimer)
        _dblTimer = null
      } else {
        // Lone click (v0.7.1): does nothing — the timer only waits to see
        // whether a second click follows within the window.
        _dblTimer = setTimeout(() => {
          _dblTimer = null
        }, DBL_WINDOW_MS)
        return
      }
    }
    toggle()
  }

  return jsxs('div', {
    onClick,
    title: tip,
    style: {
      display: 'inline-flex',
      alignItems: 'center',
      gap: '4px',
      cursor: busy ? 'default' : 'pointer',
      padding: '0 6px',
      borderRadius: '6px',
      opacity: active ? 1 : 0.55,
      fontWeight: active ? 700 : 400,
      userSelect: 'none',
    },
    children: [
      jsx('span', { key: 'i', style: { fontSize: '12px', lineHeight: 1 }, children: '\u{1F3AE}' }),
      jsx('span', { key: 't', style: { fontSize: '11px' }, children: label }),
    ],
  })
}

// --------------------------------------------------------------------------
// Settings page
// --------------------------------------------------------------------------
function Row({ label, children }) {
  return jsxs('div', {
    style: {
      display: 'flex',
      alignItems: 'baseline',
      justifyContent: 'space-between',
      gap: '12px',
      padding: '6px 0',
      borderBottom: '1px solid var(--border, rgba(128,128,128,0.15))',
    },
    children: [
      jsx('span', { style: { opacity: 0.65, fontSize: '12px', flexShrink: 0 }, children: label }),
      jsx('span', { style: { fontSize: '13px', textAlign: 'right' }, children }),
    ],
  })
}

function fmtMemory(mem) {
  if (!mem) return '—'
  const parts = []
  if (mem.gpu && typeof mem.gpu.used === 'number') {
    parts.push(`GPU ${Math.round(mem.gpu.used)}/${Math.round(mem.gpu.total || 0)} MB`)
  }
  if (mem.ram && typeof mem.ram.available === 'number') {
    parts.push(`RAM ${Math.round(mem.ram.available / 1024)} GB free`)
  }
  return parts.length ? parts.join(' · ') : '—'
}

function GamingPage() {
  const status = useValue($status)
  const active = !!(status && status.active)
  const models = (status && status.models) || []
  const autoOff = status && status.auto_off
  const [busy, setBusy] = useState(false)
  const [feedback, setFeedback] = useState(null)
  const [timeDraft, setTimeDraft] = useState('')
  const [savingTime, setSavingTime] = useState(false)
  const [savingChip, setSavingChip] = useState(false)
  // v0.7.0: the chip's toggle trigger, mirrored from the live snapshot.
  const chipMode = (status && status.chip_click) === 'double' ? 'double' : 'single'

  // Pre-fill the time input from the live schedule once.
  useEffect(() => {
    if (autoOff && autoOff !== 'off' && !timeDraft) setTimeDraft(autoOff)
  }, [autoOff])

  async function toggle() {
    setBusy(true)
    setFeedback(null)
    const res = await runCommand(active ? 'off' : 'on')
    setBusy(false)
    if (res && res.success) {
      setFeedback({
        ok: true,
        text: active
          ? 'Gaming mode off — local models are active again.'
          : 'Gaming mode on — new model turns are blocked; the model unloads once the runtime is idle.',
      })
    } else {
      setFeedback({ ok: false, text: (res && res.error) || 'Command failed.' })
    }
  }

  async function saveChip(mode) {
    if (mode === chipMode || savingChip) return
    setSavingChip(true)
    setFeedback(null)
    const res = await saveChipClick(mode)
    setSavingChip(false)
    if (res && res.success) {
      setFeedback({ ok: true, text: res.message || 'Chip setting updated.' })
    } else {
      setFeedback({ ok: false, text: (res && res.error) || 'Could not save the chip setting.' })
    }
  }

  async function saveTime() {
    setSavingTime(true)
    setFeedback(null)
    const res = await saveAutoOff(timeDraft.trim() || null)
    setSavingTime(false)
    if (res && res.success) {
      setFeedback({ ok: true, text: res.message || 'Auto-off updated.' })
    } else {
      setFeedback({ ok: false, text: (res && res.error) || 'Could not save auto-off.' })
    }
  }

  async function disableAuto() {
    setSavingTime(true)
    setFeedback(null)
    const res = await saveAutoOff(null)
    setSavingTime(false)
    if (res && res.success) {
      setFeedback({ ok: true, text: res.message || 'Auto-off disabled.' })
    } else {
      setFeedback({ ok: false, text: (res && res.error) || 'Could not disable auto-off.' })
    }
  }

  if (!status) {
    return jsx('div', {
      style: { padding: '24px 20px', opacity: 0.6, fontSize: '13px' },
      children: 'Loading gaming mode status…',
    })
  }

  const sinceLine = status && status.since ? status.since : '—'
  const noteLine = status && status.note ? status.note : ''

  return jsxs('div', {
    style: { maxWidth: '640px', margin: '0 auto', padding: '24px 20px' },
    children: [
      jsxs('div', {
        style: { display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '4px' },
        children: [
          jsx('span', { style: { fontSize: '22px' }, children: '\u{1F3AE}' }),
          jsx('h1', { style: { fontSize: '20px', fontWeight: 700, margin: 0 }, children: 'Gaming Mode' }),
          jsxs('span', {
            style: {
              fontSize: '12px',
              fontWeight: 700,
              padding: '2px 8px',
              borderRadius: '999px',
              background: active ? 'rgba(227,179,65,0.18)' : 'rgba(128,128,128,0.18)',
              color: active ? '#e3b341' : undefined,
            },
            children: [active ? 'ON' : 'off'],
          }),
        ],
      }),
      jsx('p', {
        style: { opacity: 0.65, fontSize: '13px', marginTop: '2px', marginBottom: '18px' },
        children: active
          ? (status && status.unloaded
              ? 'Local models are unloaded so your GPU is free. They reload on the first request after you turn gaming mode off.'
              : 'New model turns are blocked. Local models unload once the running work finishes, freeing your GPU; they reload on the first request after you turn gaming mode off.')
          : 'Local models are active. Turn gaming mode on to free VRAM.',
      }),

      // ---- status card ----
      jsxs('div', {
        style: {
          border: '1px solid var(--border, rgba(128,128,128,0.2))',
          borderRadius: '10px',
          padding: '8px 16px',
          marginBottom: '18px',
        },
        children: [
          jsx(Row, { label: 'Active since', children: sinceLine }),
          jsx(Row, { label: 'Local models', children: models.length ? models.join(', ') : '—' }),
          jsx(Row, { label: 'Memory', children: fmtMemory(status && status.memory) }),
          autoOff && autoOff !== 'off'
            ? jsx(Row, { label: 'Auto-off', children: `${autoOff} daily` })
            : null,
          noteLine ? jsx(Row, { label: 'Note', children: noteLine }) : null,
        ],
      }),

      // ---- main control ----
      jsxs('div', { style: { marginBottom: '18px' }, children: [
        jsx(Button, {
          variant: active ? 'destructive' : 'default',
          size: 'default',
          disabled: busy,
          onClick: toggle,
          style: { minWidth: '220px' },
          children: busy
            ? active
              ? 'Turning off…'
              : 'Turning on…'
            : active
              ? 'Turn gaming mode off'
              : 'Turn gaming mode on (free VRAM)',
        }),
      ] }),

      // ---- status-bar chip (v0.7.0) ----
      jsxs('div', {
        style: {
          border: '1px solid var(--border, rgba(128,128,128,0.2))',
          borderRadius: '10px',
          padding: '14px 16px',
          marginBottom: '18px',
        },
        children: [
          jsx('div', {
            style: { fontSize: '13px', fontWeight: 600, marginBottom: '8px' },
            children: 'Status-bar chip',
          }),
          jsx('div', {
            style: { fontSize: '12px', opacity: 0.65, marginBottom: '10px' },
            children: 'What clicking the \u{1F3AE} chip does: toggle gaming mode on a single click, or require a double click (a lone click then does nothing). Stored on the gateway, so every device reads the same choice.',
          }),
          jsxs('div', {
            style: { display: 'flex', gap: '8px', flexWrap: 'wrap' },
            children: [
              jsx(Button, {
                variant: chipMode === 'single' ? 'default' : 'secondary',
                size: 'sm',
                disabled: savingChip,
                onClick: () => saveChip('single'),
                children: 'Single click toggles',
              }),
              jsx(Button, {
                variant: chipMode === 'double' ? 'default' : 'secondary',
                size: 'sm',
                disabled: savingChip,
                onClick: () => saveChip('double'),
                children: 'Double click toggles',
              }),
            ],
          }),
        ],
      }),

      // ---- auto-off ----
      jsxs('div', {
        style: {
          border: '1px solid var(--border, rgba(128,128,128,0.2))',
          borderRadius: '10px',
          padding: '14px 16px',
          marginBottom: '18px',
        },
        children: [
          jsx('div', {
            style: { fontSize: '13px', fontWeight: 600, marginBottom: '8px' },
            children: 'Daily auto-off',
          }),
          jsx('div', {
            style: { fontSize: '12px', opacity: 0.65, marginBottom: '10px' },
            children: 'Automatically turn gaming mode off at a set time (24h).',
          }),
          jsxs('div', {
            style: { display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' },
            children: [
              jsx('input', {
                type: 'text',
                value: timeDraft,
                placeholder: 'HH:MM',
                onChange: (e) => setTimeDraft(e.target.value),
                style: {
                  width: '90px',
                  padding: '6px 8px',
                  borderRadius: '6px',
                  border: '1px solid var(--border, rgba(128,128,128,0.3))',
                  background: 'transparent',
                  color: 'inherit',
                  fontSize: '13px',
                },
              }),
              jsx(Button, {
                variant: 'secondary',
                size: 'sm',
                disabled: savingTime || !timeDraft.trim(),
                onClick: saveTime,
                children: 'Save',
              }),
              autoOff && autoOff !== 'off'
                ? jsx(Button, {
                    variant: 'ghost',
                    size: 'sm',
                    disabled: savingTime,
                    onClick: disableAuto,
                    children: 'Disable',
                  })
                : null,
            ],
          }),
        ],
      }),

      // ---- feedback ----
      feedback
        ? jsx('div', {
            style: {
              fontSize: '13px',
              padding: '10px 12px',
              borderRadius: '8px',
              marginBottom: '18px',
              background: feedback.ok ? 'rgba(63,185,80,0.12)' : 'rgba(248,81,73,0.12)',
              color: feedback.ok ? '#3fb950' : '#f85149',
            },
            children: feedback.text,
          })
        : null,

      jsx('p', {
        style: { fontSize: '12px', opacity: 0.5 },
        children: 'You can also use /gaming on · off · status · auto in any chat.',
      }),
    ],
  })
}

// --------------------------------------------------------------------------
// Plugin entry
// --------------------------------------------------------------------------
export default {
  id: PLUGIN_ID,
  name: 'Gaming Mode',
  description:
    'Pause local inference (Strata / llama.cpp) to free VRAM for gaming. The status-bar chip toggles the mode (single/double click, your choice) and a settings page covers live status, auto-off and chip behaviour.',
  defaultEnabled: true,

  register(ctx) {
    _ctx = ctx

    // Live status poller (scoped; cleaned up automatically on unload).
    refreshStatus()
    ctx.setInterval(refreshStatus, POLL_MS)

    // Status-bar chip.
    ctx.register({
      id: 'chip',
      area: STATUSBAR_AREAS.right,
      order: 15,
      render: () => jsx(GamingChip, {}),
    })

    // Sidebar navigation entry.
    ctx.register({
      id: 'nav',
      area: SIDEBAR_NAV_AREA,
      order: 40,
      data: { codicon: 'game', label: 'Gaming Mode', path: PAGE },
    })

    // Settings page route.
    ctx.register({
      id: 'page',
      area: ROUTES_AREA,
      data: { path: PAGE },
      render: () => jsx(GamingPage, {}),
    })

    // Command palette: open the page, plus direct on/off commands.
    ctx.register({
      id: 'palette-open',
      area: PALETTE_AREA,
      data: {
        id: 'gaming-mode.open',
        label: 'Gaming Mode: open settings',
        keywords: ['gaming', 'vram', 'local model'],
        run: () => host.navigate(PAGE),
      },
    })
    ctx.register({
      id: 'palette-on',
      area: PALETTE_AREA,
      data: {
        id: 'gaming-mode.on',
        label: 'Gaming Mode: turn on (free VRAM)',
        keywords: ['gaming', 'free vram', 'unload'],
        run: () => runCommand('on'),
      },
    })
    ctx.register({
      id: 'palette-off',
      area: PALETTE_AREA,
      data: {
        id: 'gaming-mode.off',
        label: 'Gaming Mode: turn off (reload models)',
        keywords: ['gaming', 'local model', 'reload'],
        run: () => runCommand('off'),
      },
    })

    // State-change toasts (v0.6.0): every real transition arrives here as
    // one event, whatever surface triggered it (chat command, palette,
    // button, auto-off timer, boot catch-up). Replayed events (reconnect)
    // refresh the chip but stay silent. Subscriptions made during
    // register() are retired with the plugin on unload/reload.
    if (typeof host.onEvent === 'function') {
      host.onEvent('plugin.' + PLUGIN_ID + '.state_changed', (event) => {
        const payload = (event && event.payload) || {}
        refreshStatus()
        if (event && event.replayed) return
        const spec = TOASTS[payload.source]
        if (!spec) return
        host.notify({
          kind: spec.kind,
          icon: 'game',
          accentColor: spec.accentColor,
          title: spec.title,
          message: spec.message,
          action: { label: 'Open settings', onClick: () => host.navigate(PAGE) },
        })
      })
    }

    ctx.onDispose(() => {
      if (_dblTimer) {
        clearTimeout(_dblTimer)
        _dblTimer = null
      }
      _ctx = null
      $status.set(null)
    })
  },
}