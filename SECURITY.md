# Security Policy

## Supported versions

Security fixes are applied to the latest released version of the
`asciichem` package on PyPI. Please upgrade to the newest release before
reporting a problem.

| Version | Supported |
|---------|-----------|
| Latest release | Yes |
| Older releases | No |

## Reporting a vulnerability

Please do **not** open a public GitHub issue for a security problem.

Report vulnerabilities privately through GitHub's private vulnerability
reporting:

<https://github.com/asciichem/asciichem-py/security/advisories/new>

(On the repository page: **Security → Report a vulnerability**.)

Please include:

- the affected `asciichem` version and Python version,
- a minimal reproduction (the input AsciiChem text, SMILES, or molfile
  and the code that was run),
- a description of the impact and any known mitigations.

We will acknowledge the report, investigate, and coordinate a fix and
disclosure with you. Please allow reasonable time for a patched release
before public disclosure.

## Scope

This policy covers the `asciichem` Python package published from this
repository: the parser, semantic model, formatters (text, MathML, HTML,
LaTeX, SVG, CML), structure interchange (SMILES, molfile), resolver,
citation, linter, and the CLI.

It does not cover:

- vulnerabilities in third-party dependencies — report those upstream
  (this repository runs a weekly `pip-audit` scan to track advisories),
- the AsciiChem specification and the other implementations
  (`asciichem-ruby`, `asciichem-ts`, `asciichem-rs`),
- vulnerabilities inside the optional extras (`rdkit`, `chemomer`,
  `plurimath`) beyond how this package calls them.
