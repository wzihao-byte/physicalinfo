"""Independently audit the Wasatch reference-only packing coverage."""

from collections import Counter, defaultdict
import csv
from decimal import Decimal
from functools import cache
from hashlib import sha256
from itertools import combinations
import json
from math import isclose
from operator import itemgetter
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "physical_cycles" / "54"
SOURCE = "8_wasatch_soil.csv"
SOURCE_SHA256 = "d1e3e681e59215c5e72d119f0f93b26ee4593782662474470a54d19b32136e58"
FIELD_NAMES = ("ID number", "VWC", "Bulk density", "Status", "Material", "Temperature_oC", "Frequency_GHz")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def pinned_source(out):
    receipt = read_json(out / "acquisition.json")
    paths = {}
    for key, item in receipt["files"].items():
        path = ROOT / item["path"]
        check(path.stat().st_size == item["bytes"] and file_sha(path) == item["sha256"], f"Source pin differs: {key}")
        paths[key] = path
    crate_path = paths["ro-crate-metadata.json"]
    [member] = [entry for entry in read_json(crate_path)["@graph"] if entry["@id"] == f"data/{SOURCE}"]
    check(file_sha(paths[SOURCE]) == SOURCE_SHA256 == member["sha256"]
          and paths[SOURCE].stat().st_size == member["bytes"] == 21081, "EIDC publisher identity differs")
    return paths[SOURCE], {key: file_sha(path) for key, path in paths.items()}


def optional_number(value):
    return None if value in ("", "NA") else Decimal(value)


def label_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        names = next(reader)
        check(all(names.count(name) == 1 for name in FIELD_NAMES), "An allowed label field is absent or repeated")
        label_fields = itemgetter(*(names.index(name) for name in FIELD_NAMES))
        for number, line in enumerate(reader, 2):
            ident, water, density, status, material, temperature, frequency = label_fields(line)
            yield (number, ident, optional_number(water), optional_number(density), status, material,
                   optional_number(temperature), optional_number(frequency))


def exact_match(panel, axis):
    # Decimal arithmetic preserves the decimal thresholds of the published rows.
    if axis == "density":
        varying, fixed, span, tolerance = 3, 2, Decimal(".15"), Decimal(".015")
    elif axis == "water":
        varying, fixed, span, tolerance = 2, 3, Decimal(".06"), Decimal(".05")
    else:
        raise ValueError(f"Unknown contrast: {axis}")
    costs = [dict() for row in panel]
    edges = []
    for left, right in combinations(range(len(panel)), 2):
        first, last = panel[left], panel[right]
        difference = abs(first[fixed] - last[fixed])
        if abs(first[varying] - last[varying]) >= span and difference <= tolerance:
            edges.append((left, right))
            costs[left][right] = difference

    @cache
    def solve(mask):
        if not mask:
            return 0, Decimal(0), ()
        low_bit = mask & -mask
        left = low_bit.bit_length() - 1
        remaining = mask ^ low_bit
        possibilities = [solve(remaining)]
        for right, cost in costs[left].items():
            if remaining >> right & 1:
                count, nuisance, pairs = solve(remaining ^ (1 << right))
                possibilities.append((count - 1, nuisance + cost, ((left, right),) + pairs))
        return min(possibilities)

    count, cost, selected = solve((1 << len(panel)) - 1)
    pairs = []
    for left, right in selected:
        first, last = sorted((panel[left], panel[right]), key=lambda row: (row[varying], row[0]))
        pairs.append({"first_row": first[0], "last_row": last[0], "water_difference": float(last[2] - first[2]),
                      "density_difference": float(last[3] - first[3]), "first_group": None, "last_group": None})
    return {"candidate_edges": len(edges), "pairs": pairs, "count": -count, "total_absolute_nuisance": float(cost)}


def inspect_labels(path):
    rows = list(label_rows(path))
    by_frequency = defaultdict(list)
    for row in rows:
        by_frequency[row[7]].append(row)
    tdr = by_frequency.pop(None)
    potential_frequency_axes = sorted(by_frequency, key=lambda frequency: (abs(frequency - Decimal("1.4")), frequency))
    reference_panel = by_frequency[potential_frequency_axes[0]]
    vwc_density = [(row[2], row[3]) for row in reference_panel]
    reference_metadata = [row[2:7] for row in reference_panel]
    frequencies = []
    for frequency in potential_frequency_axes:
        panel = by_frequency[frequency]
        ids = set(row[1] for row in panel)
        check(len({row[4:7] for row in panel}) == 1 and all(None not in row[2:4] for row in panel),
              "VNA panel lacks a common physical condition or contains a missing label")
        status, material, temperature = panel[0][4:7]
        id_is_tone = len(ids) == 1 and all(label.startswith("NA_GHz_")
                                            and abs(Decimal(label[7:]) - frequency) < Decimal("1e-9") for label in ids)
        repeated = Counter(row[2:4] for row in panel)
        unambiguous = [row for row in panel if repeated[row[2:4]] == 1]
        split = median(row[3] for row in panel)
        low = [row[2] for row in panel if row[3] <= split]
        high = [row[2] for row in panel if row[3] > split]
        overlap = [max(min(low), min(high)), min(max(low), max(high))]
        frequencies.append({"frequency_ghz": float(frequency), "rows": len(panel), "ids": sorted(ids),
                            "status": status, "material": material, "temperature_c": float(temperature),
                            "id_is_frequency": id_is_tone,
                            "density_band_split": float(split), "water_overlap": [float(v) for v in overlap],
                            "has_water_overlap": overlap[0] <= overlap[1],
                            "same_ordered_labels_as_nearest_1p4ghz": [row[2:7] for row in panel] == reference_metadata,
                            "maximum_without_group_requirement": {axis: exact_match(panel, axis)
                                                                   for axis in ("density", "water")},
                            "matching_without_repeated_labels": {axis: exact_match(unambiguous, axis)
                                                                 for axis in ("density", "water")}})
    duplicate = [{"water": float(w), "bulk_density": float(d), "positions": [i + 1 for i, b in enumerate(vwc_density)
                                                                            if b == (w, d)]}
                 for (w, d), repeats in Counter(vwc_density).items() if repeats > 1]
    tdr_with_density = sum(row[3] is not None for row in tdr)
    check(tdr_with_density == 0 and all(item["id_is_frequency"] for item in frequencies),
          "New admissible label or ID information would require a new group audit")
    optimistic = {axis: max(item["maximum_without_group_requirement"][axis]["count"] for item in frequencies)
                  for axis in ("density", "water")}
    prep_groups = 0
    return {"csv_rows": len(rows), "tdr_rows": len(tdr), "tdr_ids": dict(Counter(row[1] for row in tdr)),
            "tdr_rows_with_density": tdr_with_density, "vna_frequencies": frequencies,
            "optimistic_vna_pair_upper_bound": optimistic, "nearest_1p4ghz_duplicate_labels": duplicate,
            "nearest_1p4ghz_distinct_labels": len(set(vwc_density)), "available_preparation_group_keys": prep_groups,
            "packing_gate_passed": min(optimistic.values()) >= 6 and prep_groups >= 4
            and any(item["has_water_overlap"] for item in frequencies)}


def compare_match(actual, expected, context):
    check(actual["candidate_edges"] == expected["candidate_edges"] and actual["count"] == len(expected["pairs"]),
          f"Pair and candidate counts differ at {context}")
    for first, second in zip(actual["pairs"], expected["pairs"]):
        for key in ("first_row", "last_row", "first_group", "last_group"):
            check(first[key] == second[key], f"Matched {key} differs at {context}")
        for key in ("water_difference", "density_difference"):
            check(isclose(first[key], second[key], rel_tol=0., abs_tol=1.e-12), f"Matched {key} differs at {context}")


def compare_preview(out, independently):
    path = out / "reference_preview.json"
    expected = read_json(path)
    check(expected["acquisition_sha256"] == file_sha(out / "acquisition.json")
          and expected["reference_protocol_sha256"] == file_sha(out / "reference_protocol.md")
          and expected["csv_sha256"] == SOURCE_SHA256 and expected["physical_labels_only"],
          "Reference preview does not link the expected artifacts")
    check(expected["published_rows"] == independently["csv_rows"] and expected["tdr_rows"] == independently["tdr_rows"]
          and expected["tdr_rows_with_density"] == independently["tdr_rows_with_density"]
          and expected["passed"] == independently["packing_gate_passed"], "Reference preview gate or row counts differ")
    vna = independently["vna_frequencies"]
    check(sum(panel["rows"] for panel in vna) == expected["vna_rows"]
          and sorted(panel["frequency_ghz"] for panel in vna) == sorted(expected["vna_frequencies_ghz"])
          and all(panel["same_ordered_labels_as_nearest_1p4ghz"] for panel in vna)
          == expected["vna_repeats_exact_ordered_physical_labels"], "VNA frequency panels differ")
    canonical = {panel["frequency_ghz"]: panel for panel in expected["all_panels"]
                 if panel["frequency_ghz"] is not None}
    tdr_counts = {panel["id"]: panel["rows"] for panel in expected["all_panels"] if panel["frequency_ghz"] is None}
    check(tdr_counts == independently["tdr_ids"], "TDR ID groups differ")
    check(expected["diagnostic_vna_panel"] == canonical[vna[0]["frequency_ghz"]],
          "Reported VNA diagnostic is not the closest native tone to 1.4GHz")
    for panel in vna:
        reported = canonical[panel["frequency_ghz"]]
        check(panel["rows"] == reported["rows"] == reported["complete_density"]
              and [reported["id"]] == panel["ids"] and panel["id_is_frequency"]
              and panel["status"] == reported["status"] and panel["material"] == reported["material"]
              and panel["temperature_c"] == reported["temperature_c"] and not reported["documented_hydration_groups"],
              f"VNA physical labels differ at {panel['frequency_ghz']}GHz")
        bands = reported["density_bands"]
        check(panel["density_band_split"] == bands["split_at_density"] and panel["water_overlap"] == bands["common_water"]
              and panel["has_water_overlap"] == bands["has_water_overlap"], "VNA density-band overlap differs")
        groups = ("max_pairs_if_rows_distinct", "unique_label_diagnostic")
        audited = ("maximum_without_group_requirement", "matching_without_repeated_labels")
        for expected_key, actual_key in zip(groups, audited):
            for axis in ("density", "water"):
                compare_match(panel[actual_key][axis], reported[expected_key][axis],
                              f"{panel['frequency_ghz']}GHz/{expected_key}/{axis}")
    duplicates = [{"water": row["water"], "density": row["bulk_density"], "count": len(row["positions"])}
                  for row in independently["nearest_1p4ghz_duplicate_labels"]]
    check(duplicates == expected["diagnostic_vna_panel"]["duplicate_labels"], "VNA duplicate-label identity differs")
    return file_sha(path)


def main():
    path, hashes = pinned_source(OUTPUT)
    audit = inspect_labels(path)
    preview_sha = compare_preview(OUTPUT, audit)
    payload = {"verified": True, "fields_accessed": list(FIELD_NAMES), "source_sha256": hashes,
               "reference_preview_sha256": preview_sha, "reference_audit": audit}
    output = OUTPUT / "audit.json"
    output.write_bytes((json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(json.dumps({"verified": True, "audit_sha256": file_sha(output),
                      "upper_bounds": audit["optimistic_vna_pair_upper_bound"]}))


if __name__ == "__main__":
    main()
