# Vendored PARG artifact

`asciichem.json` is the compiled PARG grammar of the AsciiChem syntax,
vendored from the contract repository
[asciichem-grammar](https://github.com/asciichem/asciichem-grammar) — the same
artifact `asciichem-rs` embeds (`artifacts/asciichem.json`) and the Ruby
reference vendors (`lib/asciichem/engine/parg/asciichem.json`).

- Grammar version pinned by `engine.py`: **0.14.0** (`PARG_GRAMMAR_VERSION`)
- Envelope checksum (verified by `parsanol` on every load, over the
  canonicalized envelope): `sha256:4f5f5a8faa09e1b0cb4956abd8ef0ba62f2cdebc54a5bab9fc03be102d9db0f1`
- File sha256 at vendoring time:
  `2b09cd72c876794db76bb6587e97a4c1e7b78acfd25c0f4216dbd18032d18ed9`

PARG artifacts are checksummed; `parsanol` refuses a mismatched envelope,
so a stale copy fails loudly rather than parsing a different language.
