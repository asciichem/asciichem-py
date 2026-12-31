# Vendored PARG artifact

`asciichem.json` is the compiled PARG grammar of the AsciiChem syntax,
vendored from the contract repository
[asciichem-grammar](https://github.com/asciichem/asciichem-grammar) — the same
artifact `asciichem-rs` embeds (`artifacts/asciichem.json`) and the Ruby
reference vendors (`lib/asciichem/engine/parg/asciichem.json`).

- Grammar version pinned by `engine.py`: **0.13.0** (`PARG_GRAMMAR_VERSION`)
- Envelope checksum (verified by `parsanol` on every load, over the
  canonicalized envelope): `sha256:b6d1ec05df4070afbfd112abc555f6872def1854aa51f3a7859cbfee0bf46d04`
- File sha256 at vendoring time:
  `5ba6fa3923aa17c57c4f343253c05f35c2de23a49d7cbe91db5ae0e2ce7df20a`

PARG artifacts are checksummed; `parsanol` refuses a mismatched envelope,
so a stale copy fails loudly rather than parsing a different language.
