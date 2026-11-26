"""Select same-material packing and moisture contrasts using reference labels only."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import networkx as nx


OUT = Path("results/physical_cycles/54")
MEMBER = "8_wasatch_soil.csv"
REFERENCES = ("ID number", "VWC", "Status", "Material", "Porosity", "Particle density", "Bulk density",
              "Temperature_oC", "Frequency_GHz")


@dataclass(frozen=True)
class Packing:
    source_row: int
    measurement_id: str
    material: str
    hydration_group: str | None
    water: float
    density: float


def matched_pairs(packings, vary):
    if vary not in ("density", "water"):
        raise ValueError(f"Unknown independent variable {vary}")
    nuisance, minimum, maximum = ("water", .15, .015) if vary == "density" else ("density", .06, .05)
    candidates = []
    ordered = sorted(packings, key=lambda row: row.source_row)
    for first, last in combinations(ordered, 2):
        target_delta = abs(getattr(last, vary) - getattr(first, vary))
        nuisance_delta = abs(getattr(last, nuisance) - getattr(first, nuisance))
        if target_delta >= minimum - 1.e-12 and nuisance_delta <= maximum + 1.e-12:
            candidates.append((first.source_row, last.source_row, int(round(nuisance_delta * 1e10))))
    n_candidates = len(candidates)
    graph = nx.Graph()
    # Maximize pair count, then minimize the total nuisance difference; use source order for ties.
    priority = 1 << n_candidates
    for i, (first, last, delta) in enumerate(candidates):
        graph.add_edge(first, last, weight=-(delta * priority) + (1 << (n_candidates - 1 - i)))
    match = nx.max_weight_matching(graph, maxcardinality=True)
    by_id = {row.source_row: row for row in packings}
    pairs = []
    for a, b in sorted(tuple(sorted(edge)) for edge in match):
        first, last = sorted((by_id[a], by_id[b]), key=lambda row: (getattr(row, vary), row.source_row))
        pairs.append({"first_row": first.source_row, "last_row": last.source_row,
                      "water_difference": last.water - first.water, "density_difference": last.density - first.density,
                      "first_group": first.hydration_group, "last_group": last.hydration_group})
    return {"candidate_edges": n_candidates, "pairs": pairs}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value):
    if value in ("", "NA"):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite physical reference {value}")
    return result


def physical_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        parser = csv.reader(stream)
        header = next(parser)
        columns = {name: header.index(name) for name in REFERENCES}
        groups = defaultdict(list)
        for row in parser:
            fields = {name: row[columns[name]].strip() for name in REFERENCES}
            water, density, gas_void, particles, temperature, frequency = (
                number(fields[name]) for name in ("VWC", "Bulk density", "Porosity", "Particle density",
                                                   "Temperature_oC", "Frequency_GHz"))
            if not (0. <= water <= 1. and temperature == 25. and fields["Material"] == "Wasatch"):
                raise ValueError(f"Unexpected Wasatch reference coordinate at line {parser.line_num}")
            key = fields["ID number"], fields["Material"], fields["Status"], temperature, frequency
            groups[key].append({"source_row": parser.line_num, "water": water, "density": density, "porosity": gas_void,
                                "particle_density": particles})
    return groups


def density_bands(packings):
    if len({row.density for row in packings}) < 2:
        return {"has_water_overlap": False}
    split = sorted(row.density for row in packings)[len(packings) // 2]
    lower = [row.water for row in packings if row.density < split]
    higher = [row.water for row in packings if row.density >= split]
    if not lower or not higher:
        return {"split_at_density": split, "has_water_overlap": False}
    overlap = max(min(lower), min(higher)), min(max(lower), max(higher))
    return {"split_at_density": split, "water_low_band": [min(lower), max(lower)],
            "water_high_band": [min(higher), max(higher)], "common_water": list(overlap),
            "has_water_overlap": overlap[1] > overlap[0]}


def assess_panel(key, rows):
    measurement_id, material, handling, temperature, frequency = key
    packings = [Packing(row["source_row"], measurement_id, material, None, row["water"], row["density"])
                for row in rows if row["density"] is not None and row["density"] > 0.]
    labels = Counter((row.water, row.density) for row in packings)
    trusted = [row for row in packings if labels[row.water, row.density] == 1]
    bounds = {mode: matched_pairs(packings, mode) for mode in ("density", "water")}
    unique_bounds = {mode: matched_pairs(trusted, mode) for mode in ("density", "water")}
    bands = density_bands(packings)
    groups = sorted({row.hydration_group for row in packings if row.hydration_group is not None})
    checks = {"six_density_comparisons": len(unique_bounds["density"]["pairs"]) >= 6,
              "six_water_comparisons": len(unique_bounds["water"]["pairs"]) >= 6,
              "four_independent_hydration_groups_documented": len(groups) >= 4,
              "density_bands_share_water_range": bands["has_water_overlap"]}
    return {"id": measurement_id, "material": material, "status": handling, "temperature_c": temperature,
            "frequency_ghz": frequency, "instrument": "VNA" if frequency is not None else "TDR attributed by source context",
            "rows": len(rows), "complete_density": len(packings), "available_porosity": sum(r["porosity"] is not None for r in rows),
            "available_particle_density": sum(r["particle_density"] is not None for r in rows),
            "documented_hydration_groups": groups,
            "records": [vars(row) for row in packings], "duplicate_labels": [
                {"water": water, "density": density, "count": count}
                for (water, density), count in labels.items() if count > 1],
            "max_pairs_if_rows_distinct": bounds, "unique_label_diagnostic": unique_bounds, "density_bands": bands,
            "checks": checks, "passed": all(checks.values())}


def run(out=OUT):
    acquisition = out / "acquisition.json"
    item = json.loads(acquisition.read_text(encoding="utf-8"))["files"][MEMBER]
    path = Path(item["path"])
    if path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
        raise ValueError("The verified published Wasatch original changed")
    raw = physical_rows(path)
    assessments = [assess_panel(key, rows) for key, rows in raw.items()]
    vna = [panel for panel in assessments if panel["frequency_ghz"] is not None]
    tdr = [panel for panel in assessments if panel["frequency_ghz"] is None]
    vna_diagnostic = min(vna, key=lambda panel: (abs(panel["frequency_ghz"] - 1.4), panel["frequency_ghz"]))
    labels_by_frequency = [[(r["water"], r["density"]) for r in panel["records"]] for panel in vna]
    matches = [panel for panel in assessments if panel["passed"]]
    artifact = {"acquisition_sha256": sha(acquisition), "reference_protocol_sha256": sha(out / "reference_protocol.md"),
                "csv_sha256": item["sha256"], "physical_labels_only": True, "passed": bool(matches),
                "published_rows": sum(panel["rows"] for panel in assessments),
                "tdr_rows": sum(panel["rows"] for panel in tdr), "tdr_rows_with_density": sum(panel["complete_density"] for panel in tdr),
                "vna_rows": sum(panel["rows"] for panel in vna), "vna_frequencies_ghz": [x["frequency_ghz"] for x in vna],
                "vna_repeats_exact_ordered_physical_labels": all(labels == labels_by_frequency[0] for labels in labels_by_frequency),
                "diagnostic_vna_panel": vna_diagnostic, "all_panels": assessments}
    (out / "reference_preview.json").write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return artifact


if __name__ == "__main__":
    result = run()
    diagnostic = result["diagnostic_vna_panel"]["max_pairs_if_rows_distinct"]
    print(json.dumps({"passed": result["passed"], "tdr_rows_with_density": result["tdr_rows_with_density"],
                      "diagnostic_density_pairs": len(diagnostic["density"]["pairs"]),
                      "diagnostic_water_pairs": len(diagnostic["water"]["pairs"])}))
