"""Module entry point for ``python -m asciichem``.

Mirrors the ``asciichem`` console script: delegates to
:func:`asciichem.cli.main`, which runs the same dispatch and exit codes.
"""
from .cli import main

if __name__ == "__main__":
    main()
