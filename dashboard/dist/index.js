/* gaming-mode dashboard badge — slot-only plugin (header-right).
 *
 * Hand-written IIFE, no build step: React comes from
 * window.__HERMES_PLUGIN_SDK__ (never bundled). A minimal 🎮 badge in the
 * dashboard header — no pill/border, like the other header elements; the
 * state is signalled in colour (green ON / gray OFF text, plus a small
 * status dot in icon-only mode, since emoji glyphs ignore CSS colour).
 * When the sidebar collapses to the icon-only rail (container width <= 60
 * px, detected with ResizeObserver) the badge drops its text and keeps
 * only the 🎮 glyph and the dot. Polls
 * GET /api/plugins/gaming-mode/status — the same data as /gaming status.
 *
 * The tooltip is rendered into document.body with position:fixed, anchored
 * to the badge rect and clamped into the viewport: the app shell clips
 * overflow (and on narrow windows the header-right cluster can scroll out
 * of place), so an in-flow tooltip would be cut off. No HTML is built from
 * data (textContent only) — model names may contain arbitrary characters.
 */
(function () {
  "use strict";
  var SDK = window.__HERMES_PLUGIN_SDK__;
  var PLUGINS = window.__HERMES_PLUGINS__;
  if (!SDK || !SDK.React || !PLUGINS) return;

  var h = SDK.React.createElement;
  var useState = SDK.hooks.useState;
  var useEffect = SDK.hooks.useEffect;
  var useRef = SDK.hooks.useRef;

  var PLUGIN = "gaming-mode";
  var API = "/api/plugins/" + PLUGIN + "/status";
  var POLL_MS = 5000;
  var MAX_ERRORS = 3;
  var STYLE_ID = "gaming-mode-badge-style";

  function ensureStyle() {
    if (document.getElementById(STYLE_ID)) return;
    var el = document.createElement("style");
    el.id = STYLE_ID;
    el.textContent = [
      ".gm-badge-wrap{position:relative;display:inline-flex;align-items:center}",
      ".gm-badge{display:inline-flex;align-items:center;gap:4px;padding:1px 3px;font-size:11px;line-height:1.4;cursor:default;user-select:none;white-space:nowrap}",
      ".gm-badge.gm-icon{padding:1px 2px;gap:3px}",
      ".gm-ico{font-size:15px;line-height:1}",
      ".gm-badge.gm-icon .gm-ico{font-size:16px}",
      ".gm-badge-on .gm-txt{color:#10b981}",
      ".gm-badge-off .gm-txt{color:#9ca3af}",
      ".gm-dot{width:6px;height:6px;border-radius:999px;flex:none;background:#6b7280}",
      ".gm-badge-on .gm-dot{background:#10b981}",
      ".gm-tip{position:fixed;z-index:100;min-width:230px;max-width:340px;padding:8px 10px;border-radius:8px;border:1px solid rgba(127,127,127,.35);background:rgba(17,24,39,.97);color:#e5e7eb;font-size:12px;line-height:1.6;box-shadow:0 8px 24px rgba(0,0,0,.4);animation:gm-tip-in .1s ease;pointer-events:none}",
      "@keyframes gm-tip-in{from{opacity:0;transform:translateY(-2px)}to{opacity:1;transform:translateY(0)}}",
      ".gm-tip .row{display:flex;justify-content:space-between;gap:16px}",
      ".gm-tip .k{color:#9ca3af;white-space:nowrap}",
      ".gm-tip .wrap{white-space:normal;word-break:break-word}",
    ].join("");
    document.head.appendChild(el);
  }

  function mbText(mb) {
    if (typeof mb !== "number") return "n/a";
    return mb >= 1024 ? (mb / 1024).toFixed(1) + " GB" : mb + " MB";
  }

  function remainText(ts) {
    var ms = ts - Date.now();
    if (ms <= 0) return "due now";
    var m = Math.max(1, Math.round(ms / 60000));
    if (m < 60) return "in " + m + " min";
    var hh = Math.floor(m / 60);
    return "in " + hh + "h " + (m % 60) + "m";
  }

  function tipRow(tip, key, value) {
    var r = document.createElement("div");
    r.className = "row";
    var k = document.createElement("span");
    k.className = "k";
    k.textContent = key;
    var v = document.createElement("span");
    v.textContent = value;
    r.appendChild(k);
    r.appendChild(v);
    tip.appendChild(r);
  }

  function tipNote(tip, text) {
    var d = document.createElement("div");
    d.className = "wrap";
    d.textContent = text;
    tip.appendChild(d);
  }

  // --- tooltip lifecycle: plain DOM in document.body, fixed + clamped ---
  var tipEl = null;
  var tipAnchor = null;

  function hideTip() {
    if (tipEl) { tipEl.remove(); tipEl = null; }
    tipAnchor = null;
  }

  function showTip(status, anchor) {
    if (!status || !anchor) return;
    hideTip();
    var tip = document.createElement("div");
    tip.className = "gm-tip";
    tip.setAttribute("role", "tooltip");

    var title = document.createElement("div");
    title.style.fontWeight = "600";
    title.style.marginBottom = "2px";
    title.textContent = "Gaming mode — " + (status.active ? "ON" : "OFF");
    tip.appendChild(title);

    var mem = status.memory || {};
    if (status.active) tipRow(tip, "On since", status.since || "just now");
    if (mem.gpu) {
      tipRow(tip, "VRAM", mbText(mem.gpu.used_mb) + " / " + mbText(mem.gpu.total_mb));
    }
    if (mem.ram) {
      var used = mem.ram.used && mem.ram.used !== "n/a" ? mem.ram.used + " / " : "";
      tipRow(tip, "RAM", used + mem.ram.total + " (" + mem.ram.available + " free)");
    }
    if (status.models && status.models.length) {
      tipRow(tip, "Model", status.models.join(", ") +
        (status.unloaded ? " — unloaded" : " — in VRAM"));
    }
    if (status.auto_off === "off") {
      tipRow(tip, "Auto-off", "off");
    } else if (status.active && status.auto_off_ts) {
      tipRow(tip, "Auto-off", status.auto_off_local + " " + remainText(status.auto_off_ts));
    } else {
      tipRow(tip, "Auto-off", status.auto_off + " daily");
    }
    if (mem.note) tipNote(tip, mem.note);

    document.body.appendChild(tip);

    // Anchor: right edge under the badge, clamped into the viewport.
    var rect = anchor.getBoundingClientRect();
    var tw = tip.offsetWidth;
    var th = tip.offsetHeight;
    var left = rect.right - tw;
    if (left < 8) {
      left = Math.max(8, Math.min(rect.left + rect.width / 2 - tw / 2, innerWidth - tw - 8));
    }
    if (left + tw > innerWidth - 8) left = innerWidth - tw - 8;
    var top = rect.bottom + 6;
    if (top + th > innerHeight - 8 && rect.top - th - 6 > 8) {
      top = rect.top - th - 6; // flip above when there is no room below
    }
    if (top + th > innerHeight - 8) top = Math.max(8, innerHeight - th - 8);
    if (top < 8) top = 8;
    tip.style.left = left + "px";
    tip.style.top = top + "px";

    tipEl = tip;
    tipAnchor = anchor;
  }

  function StatusBadge() {
    var statusState = useState(null);
    var status = statusState[0];
    var setStatus = statusState[1];
    var errState = useState(0);
    var errors = errState[0];
    var setErrors = errState[1];
    var wrapRef = useRef(null);
    var compactState = useState(false);
    var compact = compactState[0];
    var setCompact = compactState[1];
    var lastStatus = useRef(null);
    lastStatus.current = status;

    useEffect(function () {
      var alive = true;
      function load() {
        SDK.fetchJSON(API).then(function (s) {
          if (!alive) return;
          setStatus(s);
          setErrors(0);
          if (tipEl && tipAnchor) showTip(s, tipAnchor); // refresh open tooltip
        })["catch"](function () {
          if (!alive) return;
          setErrors(function (n) { return n + 1; });
        });
      }
      load();
      var t = setInterval(load, POLL_MS);
      // A moved badge would leave the tooltip anchored to stale coordinates.
      function onMove() { hideTip(); }
      window.addEventListener("resize", onMove);
      window.addEventListener("scroll", onMove, true);
      return function () {
        alive = false;
        clearInterval(t);
        window.removeEventListener("resize", onMove);
        window.removeEventListener("scroll", onMove, true);
        hideTip();
      };
    }, []);

    // Icon-only rail: the sidebar collapses to ~52 px, where the text pill
    // clips. Observe the wrapper's row: below 60 px of width the badge drops
    // to the tinted 🎮 glyph (state in colour), above it keeps the pill.
    var mounted = status !== null;
    useEffect(function () {
      if (!mounted) return undefined;
      var node = wrapRef.current;
      if (!node || typeof ResizeObserver === "undefined") return undefined;
      var target = node.parentElement || node;
      var r = new ResizeObserver(function (entries) {
        setCompact(entries[0].contentRect.width <= 60);
      });
      r.observe(target);
      return function () { r.disconnect(); };
    }, [mounted]);

    ensureStyle();

    // Until the first answer: nothing (no layout flash). API unreachable for
    // a while: stay out of the header entirely.
    if (!status || errors >= MAX_ERRORS) return null;

    return h("span", {
      className: "gm-badge-wrap",
      ref: wrapRef,
      onMouseEnter: function () { showTip(lastStatus.current, wrapRef.current); },
      onMouseLeave: hideTip,
      onFocus: function () { showTip(lastStatus.current, wrapRef.current); },
      onBlur: hideTip,
    }, h("span", {
      className: "gm-badge " + (compact ? "gm-icon " : "") + (status.active ? "gm-badge-on" : "gm-badge-off"),
      "aria-label": status.active ? "Gaming mode ON" : "Gaming mode OFF",
      tabIndex: 0,
    }, h("span", { className: "gm-ico" }, "\u{1F3AE}"),
      compact
        ? h("span", { className: "gm-dot", "aria-hidden": "true" })
        : h("span", { className: "gm-txt" }, status.active ? "ON" : "OFF")));
  }

  PLUGINS.register(PLUGIN, function Placeholder() { return null; });
  PLUGINS.registerSlot(PLUGIN, "header-right", StatusBadge);
})();
