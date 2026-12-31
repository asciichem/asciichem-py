"""Spectrum stick-plot SVG (asciichem-ruby#347): axes with ticks and
unit labels, one stick per peak proportional to intensity, a
title/type label, and accessible <title>/<desc>. Deterministic numeric
formatting; a peak whose intensity is absent or non-numeric draws at
the default intensity 1 (full height when no numeric intensities
exist)."""
from __future__ import annotations

import math
from typing import Optional

from .model import Spectrum

WIDTH = 480
HEIGHT = 320
LEFT = 56
RIGHT = 20
TOP = 36
BOTTOM = 44
RIGHT_X = WIDTH - RIGHT
BOTTOM_Y = HEIGHT - BOTTOM
PLOT_WIDTH = RIGHT_X - LEFT
PLOT_HEIGHT = BOTTOM_Y - TOP
X_TICKS = 4
Y_TICKS = 3
FONT = "Helvetica, Arial, sans-serif"
DEFAULT_INTENSITY = 1.0


def _escape_xml(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def _escape_attr(text: str) -> str:
    return _escape_xml(text).replace('"', "&quot;")


def _numeric_value(raw: Optional[str]) -> Optional[float]:
    text = (raw or "").strip()
    if text == "":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _peak_intensity(peak) -> float:
    raw = (peak.intensity or "").strip()
    if raw == "":
        return DEFAULT_INTENSITY
    text = raw[:-1].strip() if raw.endswith("%") else raw
    value = _numeric_value(text)
    return DEFAULT_INTENSITY if value is None else value


def _round_half(value: float, digits: int) -> float:
    factor = 10 ** digits
    scaled = value * factor
    if scaled >= 0:
        rounded = math.floor(scaled + 0.5)
    else:
        rounded = -math.floor(-scaled + 0.5)
    return rounded / factor


def _format_plot_number(value: float) -> str:
    if value == 0:
        return "0"
    if value == int(value):
        return str(int(value))
    return repr(value)


def _plot_number(value: float, digits: int) -> str:
    return _format_plot_number(_round_half(value, digits))


def _text_tag(x, y, content: str, *, size: int = 11,
              anchor: Optional[str] = None,
              weight: Optional[int] = None,
              extra: Optional[str] = None) -> str:
    attributes = [f'x="{x}"', f'y="{y}"']
    if anchor is not None:
        attributes.append(f'text-anchor="{anchor}"')
    if weight is not None:
        attributes.append(f'font-weight="{weight}"')
    if extra is not None:
        attributes.append(extra)
    attributes.append(f'font-family="{FONT}"')
    attributes.append(f'font-size="{size}"')
    attributes.append('fill="currentColor"')
    return f"  <text {' '.join(attributes)}>{_escape_xml(content)}</text>"


def _line_tag(x_start, y_start, x_end, y_end, width: float) -> str:
    return (
        f'  <line x1="{x_start}" y1="{y_start}" x2="{x_end}" '
        f'y2="{y_end}" stroke="currentColor" stroke-width="{width}"/>'
    )


class _Info:
    def __init__(self, spectrum: Spectrum) -> None:
        peaks: list[tuple[float, float]] = []
        for peak in spectrum.peaks:
            x = _numeric_value(peak.position)
            if x is None:
                continue
            peaks.append((x, _peak_intensity(peak)))
        xs = [peak[0] for peak in peaks]
        low, high = 0.0, 1.0
        if xs:
            low = min(xs)
            high = max(xs)
            if high <= low:
                low -= 1.0
                high += 1.0
        ys = [peak[1] for peak in peaks]
        max_y = max(DEFAULT_INTENSITY, max(ys) if ys else DEFAULT_INTENSITY)
        type_label = (f"spectrum[{spectrum.technique}]"
                      if spectrum.technique else "spectrum")
        title = (spectrum.params.get("title") or "").strip()
        self.label = f"{type_label} — {title}" if title else type_label
        self.x_label = _axis_label("position",
                                   spectrum.params.get("xunits"))
        self.y_label = _axis_label("intensity",
                                   spectrum.params.get("yunits"))
        self.peaks = peaks
        self.count = len(peaks)
        self.low = low
        self.high = high
        self.max_y = max_y


def _axis_label(default: str, units: Optional[str]) -> str:
    trimmed = (units or "").strip()
    return default if trimmed == "" else f"{default} ({trimmed})"


def _scale_x(value: float, info: _Info) -> str:
    span = info.high - info.low
    pixel = LEFT + ((value - info.low) / span * PLOT_WIDTH)
    return _format_plot_number(_round_half(pixel, 1))


def _scale_y(value: float, info: _Info) -> str:
    clamped = 0.0 if value < 0 else value
    pixel = BOTTOM_Y - ((clamped / info.max_y) * PLOT_HEIGHT)
    return _format_plot_number(_round_half(pixel, 1))


def render_spectrum_plot(spectrum: Spectrum) -> str:
    """Renders one Spectrum as the deterministic stick-plot SVG."""
    info = _Info(spectrum)
    lines: list[str] = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append(" ".join([
        '<svg xmlns="http://www.w3.org/2000/svg"',
        f'width="{WIDTH}" height="{HEIGHT}"',
        f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img"',
        f'aria-label="{_escape_attr(info.label + " stick plot")}">',
    ]))
    lines.append(f"  <title>{_escape_xml(info.label + ' stick plot')}</title>")
    description = (f"{info.label} stick plot with {info.count} peaks; "
                   f"x: {info.x_label}, y: {info.y_label}")
    lines.append(f"  <desc>{_escape_xml(description)}</desc>")
    lines.append('  <rect width="100%" height="100%" fill="transparent"/>')
    lines.append(_text_tag(LEFT, 22, info.label, size=14, weight=600))
    lines.append(_line_tag(LEFT, TOP, LEFT, BOTTOM_Y, 1))
    lines.append(_line_tag(LEFT, BOTTOM_Y, RIGHT_X, BOTTOM_Y, 1))
    span = info.high - info.low
    for index in range(X_TICKS + 1):
        value = info.low + ((span * index) / X_TICKS)
        x = _scale_x(value, info)
        lines.append(_line_tag(x, BOTTOM_Y, x, BOTTOM_Y + 4, 1))
        lines.append(_text_tag(x, BOTTOM_Y + 17,
                               _plot_number(value, 6), anchor="middle"))
    for index in range(Y_TICKS + 1):
        value = (info.max_y * index) / Y_TICKS
        y = _scale_y(value, info)
        lines.append(_line_tag(LEFT - 4, y, LEFT, y, 1))
        label_y = _round_half(float(y) + 4, 1)
        lines.append(_text_tag(LEFT - 8, _format_plot_number(label_y),
                               _plot_number(value, 6), anchor="end"))
    lines.append(_text_tag(LEFT + (PLOT_WIDTH // 2), HEIGHT - 8,
                           info.x_label, anchor="middle"))
    y_label_x = 14
    y_label_y = TOP + (PLOT_HEIGHT // 2)
    lines.append(_text_tag(y_label_x, y_label_y, info.y_label,
                           anchor="middle",
                           extra=f'transform="rotate(-90 {y_label_x} '
                                 f'{y_label_y})"'))
    for peak_x, peak_y in info.peaks:
        x = _scale_x(peak_x, info)
        y = _scale_y(peak_y, info)
        lines.append(_line_tag(x, BOTTOM_Y, x, y, 1.5))
    lines.append("</svg>")
    return "\n".join(lines)
