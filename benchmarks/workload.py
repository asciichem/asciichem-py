"""Shared-workload benchmark (benchmark contract v1).

Reads the vendored benchmarks/workload.json (byte-identical with
asciichem-tests/benchmarks/workload.json), checks every input's
canonical Text output, and measures parse and parse + text render.

The benchmark workflow runs this on a clean runner and uploads the
asciichem-benchmark/v1 JSON artifact; the numbers feed the site's
performance guide.

Run manually:
    python benchmarks/workload.py

Environment:
    BENCH_WORKLOAD  workload JSON path (default benchmarks/workload.json)
    BENCH_SECONDS   total timing budget per suite (default 2)
    BENCH_SAMPLES   timed samples per input (default 5)
    BENCH_JSON      write the asciichem-benchmark/v1 result to this path
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, "src")

import asciichem
from asciichem import parse_text
from asciichem.text import render

WORKLOAD_PATH = Path(
    os.environ.get("BENCH_WORKLOAD") or Path(__file__).with_name("workload.json")
)
BUDGET = float(os.environ.get("BENCH_SECONDS", "2"))
SAMPLES = int(os.environ.get("BENCH_SAMPLES", "5"))


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or sys.platform


def stats(samples_us: list[float]) -> dict:
    ordered = sorted(samples_us)
    n = len(ordered)
    mean = sum(samples_us) / n
    if n % 2:
        median = ordered[n // 2]
    else:
        median = (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
    variance = sum((value - mean) ** 2 for value in samples_us) / n
    return {
        "samplesUs": [round(value, 3) for value in samples_us],
        "meanUs": round(mean, 3),
        "medianUs": round(median, 3),
        "minUs": round(ordered[0], 3),
        "maxUs": round(ordered[-1], 3),
        "stdevUs": round(math.sqrt(variance), 3),
    }


def measure_suite(name: str, inputs: list[dict], budget: float, samples: int, fn):
    slot = budget / (samples * len(inputs))
    if slot <= 0:
        raise SystemExit(f"BENCH_SECONDS too small: sample slot {slot} s")

    per_input: dict[str, list[float]] = {item["id"]: [] for item in inputs}
    for _ in range(samples):
        for item in inputs:
            source = item["source"]
            iterations = 0
            started = time.perf_counter_ns()
            elapsed_ns = 0
            while elapsed_ns < slot * 1_000_000_000:
                fn(source)
                iterations += 1
                elapsed_ns = time.perf_counter_ns() - started
            per_input[item["id"]].append(elapsed_ns / iterations / 1000.0)

    entries = []
    for item in inputs:
        entry = {"id": item["id"], "source": item["source"]}
        entry.update(stats(per_input[item["id"]]))
        entries.append(entry)
    per_input_us = sum(entry["medianUs"] for entry in entries) / len(entries)
    return {
        "name": name,
        "inputs": entries,
        "perInputUs": round(per_input_us, 3),
        "inputsPerSecond": round(1_000_000.0 / per_input_us, 3)
        if per_input_us > 0
        else 0.0,
    }


workload = json.loads(WORKLOAD_PATH.read_text(encoding="utf-8"))
inputs = workload.get("inputs", [])
if not inputs:
    raise SystemExit(f"benchmark workload {WORKLOAD_PATH} has no inputs")

# Warm-up and correctness gate: every input must parse and its canonical
# Text output must match the shared workload's expectedText.
for item in inputs:
    actual = render(parse_text(item["source"]))
    if actual != item["expectedText"]:
        raise SystemExit(
            f"benchmark correctness gate failed for {item['id']}: "
            f"expected {item['expectedText']!r}, got {actual!r}"
        )
for item in inputs:
    parse_text(item["source"])

print(
    f"AsciiChem {asciichem.__version__} — Python {platform.python_version()} "
    f"({sys.implementation.name}) — workload {workload['id']} "
    f"({len(inputs)} inputs), {BUDGET:g} s/suite, {SAMPLES} samples"
)

parse_suite = measure_suite("parse", inputs, BUDGET, SAMPLES, parse_text)
round_trip_suite = measure_suite(
    "round-trip", inputs, BUDGET, SAMPLES, lambda source: render(parse_text(source))
)

for suite in (parse_suite, round_trip_suite):
    print(f"{suite['name']}:")
    for entry in suite["inputs"]:
        print(
            f"  {entry['id']:<24} {entry['medianUs']:7.1f} µs median "
            f"(min {entry['minUs']:.1f}, max {entry['maxUs']:.1f}, "
            f"sd {entry['stdevUs']:.1f})"
        )
    print(
        f"{suite['name'] + ':':<12} {suite['perInputUs']:7.1f} µs/input "
        f"({suite['inputsPerSecond']:.0f} inputs/s)"
    )

result = {
    "schema": "asciichem-benchmark/v1",
    "implementation": "asciichem-py",
    "version": asciichem.__version__,
    "runtime": f"Python {platform.python_version()} ({sys.implementation.name})",
    "platform": platform.platform(),
    "cpu": cpu_model(),
    "timestamp": datetime.now(timezone.utc)
    .isoformat(timespec="seconds")
    .replace("+00:00", "Z"),
    "commit": os.environ.get("GITHUB_SHA", ""),
    "workload": {"id": workload["id"], "schema": workload["schema"]},
    "budgetSeconds": BUDGET,
    "samples": SAMPLES,
    "suites": [parse_suite, round_trip_suite],
}
json_path = os.environ.get("BENCH_JSON")
if json_path:
    Path(json_path).write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
