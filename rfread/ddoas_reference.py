"""Prepare temperature and gravimetry pairs before reading published RF columns."""

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys


OUT = Path("results/physical_cycles/53")
WHEEL = Path("output/ddoas_cache/runtime/xlrd-2.0.2-py2.py3-none-any.whl")
WHEEL_SHA256 = "ea762c3d29f4cca48d82df517b6d89fbce4db3107f9d78713e48cd321d5c9aa9"
WORKBOOKS = ("BV.xls", "AK2.xls", "TM.xls", "SI.xls")


@dataclass(frozen=True)
class Sample:
    water: float
    dry_density: float
    ri_column: int
    attenuation_column: int | None

    @property
    def label(self):
        return self.water, self.dry_density


@dataclass(frozen=True)
class Panel:
    name: str
    temperature_c: float
    first_frequency_row: int
    frequencies_hz: tuple[float, ...]
    samples: tuple[Sample, ...]


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def workbook_reader():
    if sha256(WHEEL) != WHEEL_SHA256:
        raise ValueError("Pinned xlrd wheel has changed")
    sys.path.insert(0, str(WHEEL.resolve()))
    import xlrd
    if xlrd.__version__ != "2.0.2" or str(WHEEL.resolve()) not in str(Path(xlrd.__file__)):
        raise RuntimeError("The loaded XLS reader does not originate from the verified wheel")
    return xlrd


def workbook_paths(out=OUT):
    provenance = json.loads((out / "acquisition.json").read_text(encoding="utf-8"))
    if tuple(provenance["workbook_keys"]) != WORKBOOKS:
        raise ValueError("The acquired set of soil-source workbooks changed")
    for key in WORKBOOKS:
        item = provenance["files"][key]
        path = Path(item["path"])
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Changed workbook {key}")
        yield key, path


def label_columns(sheet, start, stop):
    labels = {}
    for column in range(start, stop):
        water, density = (sheet.cell_value(row, column) for row in (2, 3))
        if water == density == "":
            continue
        if not (isinstance(water, float) and isinstance(density, float) and
                0. <= water <= 1. and 0. < density <= 2.5):
            raise ValueError(f"Unexpected gravimetric label in {sheet.name} column {column}")
        labels[column] = (water, density)
    return labels


def read_panel(sheet):
    match = re.fullmatch(r"t\s*=\s*(-?\d+(?:\.\d+)?)", sheet.name, re.IGNORECASE)
    temperature_header = re.fullmatch(r"t\s*=\s*(-?\d+(?:\.\d+)?)\s*°C", str(sheet.cell_value(0, 2)).strip(), re.IGNORECASE)
    if (not match or not temperature_header or float(temperature_header[1]) != float(match[1]) or
            sheet.cell_value(2, 2).strip() != "W" or sheet.cell_value(3, 2).split() != ["r", "F"]):
        raise ValueError(f"Unrecognized temperature or gravimetric fields in {sheet.name}")
    title = [str(value).strip().lower() for value in sheet.row_values(1)]
    if title[3] not in {"refractive index, n", "ri, n"}:
        raise ValueError(f"Expected refractive index block in {sheet.name}")
    [attenuation_start] = [i for i, item in enumerate(title) if item in {"normalized attenuation coefficient, k", "nac, k"}]
    ri = label_columns(sheet, 3, attenuation_start)
    attenuation = label_columns(sheet, attenuation_start, sheet.ncols)
    counts = Counter(attenuation.values())
    k_by_label = {label: col for col, label in attenuation.items() if counts[label] == 1}
    samples = tuple(Sample(*label, col, k_by_label.get(label)) for col, label in ri.items())
    frequencies = sheet.col_values(2, start_rowx=4)
    end = next((i for i, val in enumerate(frequencies) if val == ""), len(frequencies))
    stop = 4 + end
    if (any(val != "" for val in frequencies[end:]) or end < 2 or
            any(not isinstance(value, float) or not math.isfinite(value) or value <= 0. for value in frequencies[:end]) or
            any(b <= a for a, b in zip(frequencies[:end], frequencies[1:end])) or
            sheet.col_values(1, start_rowx=4, end_rowx=stop) != list(range(1, end + 1))):
        raise ValueError(f"Frequency and ordinal axes disagree in {sheet.name}")
    return Panel(sheet.name, float(match[1]), 4, tuple(frequencies[:end]), samples)


def unique_samples(samples):
    counts = Counter(sample.label for sample in samples)
    return {sample.label: sample for sample in samples if counts[sample.label] == 1}


def assess_pair(warm, cold):
    unique_warm, unique_cold = (unique_samples(panel.samples) for panel in (warm, cold))
    shared = {label for label in unique_warm if label in unique_cold}
    warm_order = [sample.label for sample in warm.samples if sample.label in shared]
    cold_order = [sample.label for sample in cold.samples if sample.label in shared]
    labels = [label[0] for label in warm_order]
    low, high = (min(labels), max(labels)) if labels else (None, None)
    compatible = warm_order == cold_order
    reasons = []
    if not compatible:
        reasons.append("shared labels change column order")
    if len(shared) < 4:
        reasons.append("fewer than four uniquely matched preparations")
    if labels and (low > .075 or high < .20 or high - low < .15):
        reasons.append("gravimetric range or near-dry / wetter controls unavailable")
    return {"warm_sheet": warm.name, "cold_sheet": cold.name, "warm_c": warm.temperature_c, "cold_c": cold.temperature_c,
            "matched_labels": len(labels), "range_of_water": [low, high], "order_consistent": compatible,
            "frequency_overlap_hz": [max(min(warm.frequencies_hz), min(cold.frequencies_hz)),
                                     min(max(warm.frequencies_hz), max(cold.frequencies_hz))],
            "reasons": reasons}, [
                {"water": label[0], "dry_density": label[1],
                 "warm_columns": [unique_warm[label].ri_column, unique_warm[label].attenuation_column],
                 "cold_columns": [unique_cold[label].ri_column, unique_cold[label].attenuation_column]}
                for label in warm_order
            ]


def describe_panel(panel):
    return {"sheet": panel.name, "temperature_c": panel.temperature_c, "first_frequency_row": panel.first_frequency_row,
            "frequency_rows": len(panel.frequencies_hz),
            "frequency_range_hz": [min(panel.frequencies_hz), max(panel.frequencies_hz)],
            "samples": [asdict(sample) for sample in panel.samples]}


def select_panel(panels):
    pairs = [assess_pair(warm, cold) for warm in panels if 5 <= warm.temperature_c <= 25
             for cold in panels if -20 <= cold.temperature_c <= -5]
    good = [(stats, labels) for stats, labels in pairs if not stats["reasons"]]
    best = min(good, key=lambda pair: (-pair[0]["matched_labels"], abs(pair[0]["warm_c"] - 20) + abs(pair[0]["cold_c"] + 10),
                                      pair[0]["warm_c"], pair[0]["cold_c"]), default=None)
    return {"sheets": [describe_panel(panel) for panel in panels],
            "tested_temperature_pairs": [stats for stats, _ in pairs],
            "selected": best[0] | {"preparations": best[1]} if best else None}


def reference_screen(out=OUT):
    reader = workbook_reader()
    sites = {}
    for key, path in workbook_paths(out):
        book = reader.open_workbook(path, on_demand=True)
        try:
            panels = []
            for name in book.sheet_names():
                panels.append(read_panel(book.sheet_by_name(name)))
                book.unload_sheet(name)
            sites[key.removesuffix(".xls")] = select_panel(panels)
        finally:
            book.release_resources()
    preferred = {key: item["selected"] for key, item in sites.items() if item["selected"]}
    result = {"acquisition_sha256": sha256(out / "acquisition.json"),
              "reference_protocol_sha256": sha256(out / "reference_protocol.md"), "xls_reader_sha256": WHEEL_SHA256,
              "passed": len(preferred) >= 3, "eligible_sources": list(preferred),
              "paired_preparations": sum(site["matched_labels"] for site in preferred.values()),
              "sites": sites}
    (out / "reference_preview.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    answer = reference_screen()
    print(json.dumps({key: answer[key] for key in ("passed", "eligible_sources", "paired_preparations")}))
