# Locale catalogs

English is the **base language**: the English strings live in `gaming/i18n.py`
(`_M`), and every missing translation falls back to them per key.

## Adding a language

1. Create `locales/<lang>.json` with **only the keys you override**:

   ```json
   { "off_already": "La modalità gaming è già OFF." }
   ```

   The full key list is the `_M` dict in `gaming/i18n.py`.
2. Commit. No code changes.

The catalog is picked up on the next gateway start when the active language
matches `<lang>`, resolved exactly like Hermes itself:
`HERMES_LANGUAGE` env (per-profile `.env`) > the profile's `display.language`
config > `en`.

## Rules

- `<lang>` is the lowercase language id, same as Hermes' `display.language`
  (e.g. `it`, `de`, `zh-hant`).
- Values are plain strings. Placeholders (`{models}`, `{since}`, `{hour}`, …)
  must match the English key — a mismatched key renders in English at runtime.
- Keys not present in the catalog fall back to English automatically.

## Target language set

The intended set is the 17 languages Hermes bundles (see
[Language packs](https://hermes-agent.nousresearch.com/docs/user-guide/features/language-packs)):

`en` (base), `af`, `ar`, `de`, `es`, `fr`, `ga`, `hu`, `it`, `ja`, `ko`, `pt`,
`ru`, `tr`, `uk`, `zh`, `zh-hant`.

All 16 non-English languages of the target set ship with a full catalog. If
Hermes adds new base languages, add one file per language with the same
pattern.
