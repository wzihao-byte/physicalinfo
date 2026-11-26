"""Reproduce the author's single-chirp complex subtraction on the right node."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .delft_reflector import OUT, SEARCH_M, TARGET_HALF_M, NFFT, processing_range, validate_frozen, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "author_diagnostic.json")
    options = parser.parse_args()
    validate_frozen(OUT)
    source = json.loads((OUT / "acquisition.json").read_text(encoding="utf-8"))
    sys.path.insert(0, source["official_parser"]["path"])
    from python_parser import parse_dopplium_raw

    members = source["members"]
    config = members["reflector"]["header"]["configuration"]
    ranges, _, _ = processing_range(config["n_samples_per_chirp"], config["sample_rate_ksps"],
                                     config["slope_mhz_per_us"])
    target = source["geometry"]["laser_range_m"]
    inside = abs(ranges - target) <= TARGET_HALF_M
    usable = (ranges >= SEARCH_M[0]) & (ranges <= SEARCH_M[1])
    channels = []
    for condition in ("reflector", "empty"):
        adc, _ = parse_dopplium_raw(members[condition]["path"], start_frame=79, max_frames=1,
                                   return_complex=True, cast="float64", verbose=0)
        channels.append(adc[:, 59, :8, 0])
    difference = channels[0] - channels[1]
    summed = abs(np.fft.fft(difference, n=NFFT, axis=0)).sum(axis=1)
    winner = int(np.argmax(summed))
    restricted = int(np.argmax(np.where(usable, summed, -np.inf)))
    split_peak = int(np.argmax(np.where(inside, summed, -np.inf)))
    value = {
        "purpose": "single author method diagnostic, not a frozen attribution criterion",
        "zero_based_indices": {"frame": 79, "chirp": 59, "channels": list(range(8))},
        "global_peak_index": winner,
        "peak_m_physical_grid": float(ranges[winner]),
        "peak_m_author_plot_linspace": float(np.linspace(0, 11.99, NFFT)[winner]),
        "restricted_search_peak_m": float(ranges[restricted]),
        "max_laser_gate_m": float(ranges[split_peak]),
        "laser_gate_max_to_restricted_peak_amplitude": float(summed[split_peak] / summed[restricted]),
    }
    write_json(options.output, value)
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
