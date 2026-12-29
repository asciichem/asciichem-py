"""Shared-workload benchmark (#185): the ten inputs every runtime's
benchmark pins (asciichem-ruby benchmarks/README.md). Measures parse
and parse + text render over fixed time budgets, so a fast and a slow
engine both get stable per-input numbers. The benchmark workflow runs
this on a clean runner; the numbers feed the site's performance guide.

Run manually:
    python benchmarks/workload.py

BENCH_SECONDS (default 2) sets the time budget per suite.
"""
import os
import platform
import sys
import time

sys.path.insert(0, "src")

import asciichem
from asciichem import parse_text
from asciichem.text import render

WORKLOAD = ["H_2O", "Ca^2+", "SO_4^2-", "(R)-CH_3CH(OH)COOH",
            "2H_2 + O_2 -> 2H_2O", "N_2 + 3H_2 <=>[Fe][400C] 2NH_3",
            "C1-C-C-C-C-C1", "CH_3-CH_2-OH",
            '^14C @name("carbon-14") @cas("14104-86-4")',
            "A ->[heat] B ->[cool] C"]

BUDGET = float(os.environ.get("BENCH_SECONDS", "2"))


def measure(label, fn):
    for s in WORKLOAD:
        fn(s)  # warm-up + correctness gate
    iterations = 0
    started = time.perf_counter()
    elapsed = 0.0
    while elapsed < BUDGET:
        for s in WORKLOAD:
            fn(s)
        iterations += 1
        elapsed = time.perf_counter() - started
    per_input = elapsed / (iterations * len(WORKLOAD))
    print(f"{label + ':':<12}{iterations:>6d} batches of 10 in "
          f"{elapsed:5.2f} s → {per_input * 1_000_000:7.1f} µs/input "
          f"({1 / per_input:.0f} inputs/s)")


print(f"AsciiChem {asciichem.__version__} — Python "
      f"{platform.python_version()} ({sys.implementation.name}) — "
      f"shared workload ({len(WORKLOAD)} inputs), {BUDGET:g} s per suite")
measure("parse", parse_text)
measure("round-trip", lambda s: render(parse_text(s)))
