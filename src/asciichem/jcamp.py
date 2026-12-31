"""JCAMP-DX (IUPAC spectral data exchange) ingestion into the spectrum
model (asciichem-ruby#347): the Python mirror of AsciiChem::Jcamp.

    parse_jcamp(source)   # Formula with one Spectrum
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from .model import Formula, ParseError, Spectrum, SpectrumPeak

TYPE_MAP = {
    "INFRARED SPECTRUM": "ir",
    "INFRARED": "ir",
    "IR SPECTRUM": "ir",
    "NMR SPECTRUM": "nmr",
    "MASS SPECTRUM": "ms",
    "MS SPECTRUM": "ms",
    "RAMAN SPECTRUM": "raman",
    "UV/VIS SPECTRUM": "uv-vis",
    "UV-VIS SPECTRUM": "uv-vis",
    "FLUORESCENCE SPECTRUM": "fluorescence",
}

HANDLED_RECORDS = {
    "TITLE", "JCAMP-DX", "XUNITS", "YUNITS", "FIRSTX", "LASTX",
    "NPOINTS", "XFACTOR", "YFACTOR", "FIRSTY", "DATA TYPE",
}

IGNORED_RECORDS = {
    "DATA CLASS", "ORIGIN", "OWNER", "DATE", "TIME", "RESOLUTION",
    "MOLFORM", "TEMPERATURE", "PRESSURE", "CONCENTRATION",
    "SAMPLING PROCEDURE", "PATH LENGTH", "BLOCKS",
    "MAXY", "MINY", "DELTAX", "CAS REGISTRY NO",
}

DATA_RECORDS = {"PEAK TABLE", "XYDATA", "XYPOINTS"}

_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _format_number(value: float) -> str:
    if value == 0:
        return "0"
    if value == int(value):
        return str(int(value))
    return repr(value)


@dataclass(frozen=True)
class _Record:
    value: str
    line: int


@dataclass
class _DataRecord:
    label: str
    form: str
    lines: list[tuple[str, int]] = field(default_factory=list)
    line: int = 0


def _strip_comment(line: str) -> str:
    cut = line.find("$$")
    return line[:cut].rstrip() if cut >= 0 else line


class _Parser:
    def __init__(self, source: str):
        self._lines = source.split("\n")
        self._records: dict[str, _Record] = {}
        self._data: Optional[_DataRecord] = None

    def parse(self) -> Formula:
        index = 0
        saw_end = False
        while index < len(self._lines):
            line = self._lines[index].replace("\r", "")
            line_number = index + 1
            index += 1
            if line.strip() == "" or line.strip().startswith("$$"):
                continue
            if not line.startswith("##"):
                raise ParseError(
                    f"unexpected JCAMP-DX line {json.dumps(line)} "
                    f"(line {line_number})"
                )
            label, value = self._split_record(_strip_comment(line),
                                              line_number)
            upper = label.upper()
            if upper == "END":
                saw_end = True
                break
            index = self._handle_record(upper, label, value,
                                        line_number, index)
        if not saw_end:
            raise ParseError(
                "JCAMP-DX missing ##END= record (truncated file)"
            )
        return self._build()

    def _handle_record(self, upper: str, label: str, value: str,
                       line_number: int, index: int) -> int:
        if upper.startswith("$"):
            return index
        if upper in DATA_RECORDS:
            if self._data is not None:
                raise ParseError(
                    f"duplicate JCAMP-DX data record ##{label} "
                    f"(line {line_number})"
                )
            form = self._data_form(value, upper, line_number)
            index, lines = self._collect_data_lines(index)
            self._data = _DataRecord(label=upper, form=form, lines=lines,
                                     line=line_number)
            return index
        if upper in IGNORED_RECORDS:
            return index
        if upper not in HANDLED_RECORDS:
            raise ParseError(
                f"unsupported JCAMP-DX record ##{label} "
                f"(line {line_number})"
            )
        self._records[upper] = _Record(value=value, line=line_number)
        return index

    @staticmethod
    def _split_record(record: str, line_number: int) -> tuple[str, str]:
        body = record[2:]
        equals = body.find("=")
        if equals < 0:
            raise ParseError(
                f"malformed JCAMP-DX record at line {line_number}"
            )
        label = body[:equals].strip()
        value = body[equals + 1:].strip()
        if label == "":
            raise ParseError(
                f"malformed JCAMP-DX record at line {line_number}"
            )
        return label, value

    def _collect_data_lines(
            self, index: int) -> tuple[int, list[tuple[str, int]]]:
        lines: list[tuple[str, int]] = []
        current = index
        while current < len(self._lines):
            raw = self._lines[current].replace("\r", "")
            if raw.startswith("##"):
                break
            line_number = current + 1
            current += 1
            text = _strip_comment(raw)
            if text.strip() != "":
                lines.append((text, line_number))
        return current, lines

    @staticmethod
    def _data_form(value: str, label: str, line_number: int) -> str:
        text = value.strip()
        match = re.match(r"^\((.*)\)$", text)
        inner = match.group(1) if match else text
        normalized = re.sub(r"\s+", "", inner.upper())
        if normalized == "XY..XY":
            form = "xy"
        elif normalized == "X++(Y..Y)":
            form = "xpp"
        else:
            form = ""
        if form == "":
            raise ParseError(
                f"unsupported JCAMP-DX data form {json.dumps(value)} "
                f"(line {line_number})"
            )
        if label != "XYDATA" and form != "xy":
            raise ParseError(
                f"unsupported JCAMP-DX data form {json.dumps(value)} "
                f"for ##{label} (line {line_number})"
            )
        return form

    def _build(self) -> Formula:
        technique = self._spectrum_type()
        if self._data is None:
            raise ParseError(
                "JCAMP-DX has no data record "
                "(PEAK TABLE, XYDATA, or XYPOINTS)"
            )
        params: dict[str, str] = {}
        for record, key in [("TITLE", "title"), ("XUNITS", "xunits"),
                            ("YUNITS", "yunits")]:
            entry = self._records.get(record)
            text = (entry.value if entry else "").strip()
            if text != "":
                params[key] = text
        peaks = _DataReader(self._records).read(self._data)
        return Formula(nodes=[Spectrum(technique=technique, params=params,
                                       peaks=peaks)])

    def _spectrum_type(self) -> str:
        record = self._records.get("DATA TYPE")
        if record is None:
            raise ParseError("JCAMP-DX missing ##DATA TYPE=")
        key = re.sub(r"\s+", " ", record.value.strip().upper())
        mapped = TYPE_MAP.get(key)
        if mapped is not None:
            return mapped
        raise ParseError(
            f"unsupported JCAMP-DX DATA TYPE "
            f"{json.dumps(record.value.strip())} (line {record.line})"
        )


class _DataReader:
    def __init__(self, records: dict[str, _Record]):
        self._records = records

    def read(self, data: _DataRecord) -> list[SpectrumPeak]:
        if data.form == "xpp":
            return self._parse_xpp(data)
        return self._parse_pairs(data)

    def _parse_pairs(self, data: _DataRecord) -> list[SpectrumPeak]:
        xfactor = self._factor("XFACTOR")
        yfactor = self._factor("YFACTOR")
        tokens = self._pair_tokens(data)
        if len(tokens) % 2 != 0:
            raise ParseError(
                "JCAMP-DX pair data needs an even number of values "
                f"(line {tokens[-1][1]})"
            )
        peaks: list[SpectrumPeak] = []
        for start in range(0, len(tokens), 2):
            x_token, y_token = tokens[start], tokens[start + 1]
            x = self._numeric(x_token[0], "X value", x_token[1]) * xfactor
            y = self._numeric(y_token[0], "Y value", y_token[1]) * yfactor
            peaks.append(self._peak(x, y))
        return peaks

    @staticmethod
    def _pair_tokens(data: _DataRecord) -> list[tuple[str, int]]:
        tokens: list[tuple[str, int]] = []
        for text, line_number in data.lines:
            for token in re.split(r"[,\s]+", text):
                if token != "":
                    tokens.append((token, line_number))
        if not tokens:
            raise ParseError(
                f"JCAMP-DX data record is empty (line {data.line})"
            )
        return tokens

    def _parse_xpp(self, data: _DataRecord) -> list[SpectrumPeak]:
        npoints = self._point_count()
        delta = self._x_step(npoints)
        xfactor = self._factor("XFACTOR")
        yfactor = self._factor("YFACTOR")
        peaks: list[SpectrumPeak] = []
        for text, line_number in data.lines:
            peaks.extend(self._xpp_row(text, line_number, delta,
                                       xfactor, yfactor))
        if len(peaks) != npoints:
            raise ParseError(
                f"JCAMP-DX ##NPOINTS={npoints} but data holds "
                f"{len(peaks)} points"
            )
        return peaks

    def _point_count(self) -> int:
        record = self._records.get("NPOINTS")
        if record is None:
            raise ParseError(
                "JCAMP-DX X++(Y..Y) data needs ##NPOINTS="
            )
        value = self._numeric(record.value, "##NPOINTS", record.line)
        if value != int(value) or int(value) <= 0:
            raise ParseError(
                f"JCAMP-DX ##NPOINTS: invalid count "
                f"{json.dumps(record.value)} (line {record.line})"
            )
        return int(value)

    def _x_step(self, npoints: int) -> float:
        firstx = self._ldr_number("FIRSTX")
        lastx = self._ldr_number("LASTX")
        if npoints > 1 and (firstx is None or lastx is None):
            raise ParseError(
                "JCAMP-DX X++(Y..Y) data needs ##FIRSTX= and ##LASTX="
            )
        if npoints > 1:
            assert firstx is not None and lastx is not None
            return (lastx - firstx) / (npoints - 1)
        return 0.0

    def _xpp_row(self, text: str, line_number: int, delta: float,
                 xfactor: float, yfactor: float) -> list[SpectrumPeak]:
        tokens = [token for token in re.split(r"[,\s]+", text) if token != ""]
        if len(tokens) < 2:
            raise ParseError(
                "JCAMP-DX X++(Y..Y) line needs an X value and Y values "
                f"(line {line_number})"
            )
        x_start = self._numeric(tokens[0], "X value", line_number) * xfactor
        peaks: list[SpectrumPeak] = []
        for offset, token in enumerate(tokens[1:]):
            y = self._numeric(token, "Y value", line_number) * yfactor
            peaks.append(self._peak(x_start + offset * delta, y))
        return peaks

    @staticmethod
    def _peak(x: float, y: float) -> SpectrumPeak:
        return SpectrumPeak(position=_format_number(x),
                            intensity=_format_number(y))

    def _factor(self, label: str) -> float:
        value = self._ldr_number(label)
        return 1.0 if value is None else value

    def _ldr_number(self, label: str) -> Optional[float]:
        record = self._records.get(label)
        if record is None:
            return None
        return self._numeric(record.value, f"##{label}", record.line)

    @staticmethod
    def _numeric(text: str, what: str, line_number: int) -> float:
        cleaned = text.strip()
        if not _NUMBER.match(cleaned):
            raise ParseError(
                f"JCAMP-DX {what}: invalid number {json.dumps(text)} "
                f"(line {line_number})"
            )
        return float(cleaned)


def parse_jcamp(source: str) -> Formula:
    """Parses JCAMP-DX text into a Formula with one Spectrum node."""
    return _Parser(source).parse()


__all__ = ["parse_jcamp"]
