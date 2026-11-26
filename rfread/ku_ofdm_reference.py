"""Screen independent optical positions and the OFDM recording schedule."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .ku_ofdm_geometry import PATH_RESOLUTION_M, comparison_candidates, excess_distance_m


OUT = Path("results/physical_cycles/51")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def screen(geometry, run):
    rows = sorted(geometry["positions"], key=lambda row: row["position_index"])
    labels = [row["position_index"] for row in rows]
    if labels != list(range(1, 17)):
        raise ValueError("Unexpected target position index in the optical coordinates")
    tx = np.array(geometry["tx_xy_m"])
    rx = np.array(geometry["rx_xy_m"])
    coordinates = np.array([row["xy_m"] for row in rows])
    if tx.shape != (2, 2) or rx.shape != (4, 2):
        raise ValueError("Expected the published 2 Tx and 4 Rx planar configuration")
    excess = excess_distance_m(tx, rx, coordinates)
    stored = np.stack([row["excess_path_m_by_tx_rx"] for row in rows], axis=-1)
    np.testing.assert_allclose(excess, stored, atol=1e-9, rtol=0.)
    stream_ids = geometry["tx_stream_ids"]
    present = {str(i): dict.fromkeys(stream_ids, 0) for i in labels}
    empty = dict.fromkeys(stream_ids, 0)
    for frame in run["frames"]:
        stream, = frame["active_tx_stream_ids"]
        if frame["stage"] == "target":
            present[str(frame["position_index"])][stream] += 1
        elif frame["stage"] == "background_reference":
            empty[stream] += 1
        else:
            raise ValueError("Unexpected OFDM measurement stage")
    if any(count != 20 for table in (*present.values(), empty) for count in table.values()):
        raise ValueError("Missing original target or background repeats")
    groups = {}
    for key, cutoff in (("one_bin", PATH_RESOLUTION_M), ("half_bin", PATH_RESOLUTION_M / 2)):
        candidates = comparison_candidates(excess, minimum_gap_m=cutoff)
        used, sign_by_pair = set(), {}
        for candidate in candidates:
            i, j = (labels[candidate[field]] for field in ("first_position_index", "last_position_index"))
            candidate.update(first_position=i, last_position=j)
            used.update((i, j))
            sign_by_pair.setdefault((i, j), set()).add((candidate["tx"], int(np.sign(candidate["delta_m"]))))
        groups[key] = {"candidates": candidates, "distinct_positions": sorted(used), "distinct_pose_pairs": len(sign_by_pair),
                       "opposite_direction_on_both_tx": sum((0, 1) in a and (1, -1) in a or (0, -1) in a and (1, 1) in a
                                                            for a in sign_by_pair.values())}
    ranges = [{"tx": i, "rx": j, "min_excess_m": float(a.min()), "max_excess_m": float(a.max()),
               "positions_separated_from_direct": int((a >= PATH_RESOLUTION_M).sum())}
              for i, link in enumerate(excess) for j, a in enumerate(link)]
    separated = [row for row in ranges if row["positions_separated_from_direct"]]
    return {
        "path_resolution_m": PATH_RESOLUTION_M, "source_has_target_and_background": True,
        "background_per_tx": empty, "frames_per_target_position": present, "ranges": ranges,
        "candidate_groups": groups,
        "geometry_usable": len({row["rx"] for row in groups["one_bin"]["candidates"]}) >= 2
        and len(groups["one_bin"]["distinct_positions"]) >= 8 and len(separated) >= 2,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    acquisition = args.output / "acquisition.json"
    sources = json.loads(acquisition.read_text(encoding="utf-8"))
    run_path = Path(sources["files"]["run.json"]["path"])
    run_digest = sha256(run_path)
    if run_digest != sources["files"]["run.json"]["sha256"]:
        raise ValueError("Run manifest fingerprint differs from acquisition")
    preview = screen(sources["geometry"], json.loads(run_path.read_text(encoding="utf-8-sig")))
    preview["sources_sha256"] = {"run.json": run_digest, "acquisition.json": sha256(acquisition)}
    path = args.output / "reference_preview.json"
    path.write_text(json.dumps(preview, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"geometry_usable": preview["geometry_usable"],
                      **{name: len(group["candidates"]) for name, group in preview["candidate_groups"].items()}}))


if __name__ == "__main__":
    main()
