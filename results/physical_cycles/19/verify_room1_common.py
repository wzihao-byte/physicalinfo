"""Post-hoc check: apply round 19's one-dimensional baseline to the eight-person Room 1 panels.

Run after round 19 was scored. Uses the frozen round 17 source snapshot and round 19 definitions:
  D = K X          frozen three-open-link map, source template removed
  B = b * q        q is the mean of the open links divided by the source scales; b is fitted on the source
  C = K (s_o * q)  the frozen K fed only the common part
  T                leave-one-person-out mean hidden trace of the same Room 1 panel (descriptive only)
Room 1 events were already scored with D in rounds 15-17; B, C and T are computed here for the first time.
Room 3 is recomputed only to check that this script reproduces round 19 to rounding error.
Intervals resample the eight people with replacement (20,000 draws, seed 2611); one room, one date.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from rfread.widar_common_motion import fit_baseline, predictions  # noqa: E402
from rfread.widar_draw_rooms import FROZEN_SHA, SNAPSHOT, subset  # noqa: E402
from rfread.widar_latent_traces import read_cohort  # noqa: E402

R = HERE.parent
ROOM1 = {
    "seen_pushpull_sweep": R / "13" / "room1panel.npz",
    "clap": R / "15" / "room1clap.npz",
    "slide": R / "16" / "room1slide.npz",
    "drawo": R / "17" / "room1drawo.npz",
}
ROOM3 = {"old": R / "18" / "room3drawo.npz", "new": HERE / "room3_repeat34.npz"}
CONTRASTS = {"D_vs_zero": ("zero", "D"), "B_vs_zero": ("zero", "B"), "D_vs_B": ("B", "D"),
             "D_vs_C": ("C", "D"), "B_vs_B_swap": ("B_swap", "B"), "D_vs_D_swap": ("D_swap", "D"),
             "T_vs_zero": ("zero", "T"), "B_vs_T": ("T", "B")}
DRAWS = 20000


def event_mse(data, params):
    scale = np.asarray(params["source_sd_hz"])
    trace, swap, people = data["trace"], data["swap"], data["person"]
    per_layout = {}
    for layout in params["layouts"]:
        h = layout["held"]
        y = trace[:, h]
        p = predictions(trace, scale, layout)
        masked = trace.copy()
        masked[:, h] = np.nan
        blind = predictions(masked, scale, layout)
        for k in ("full", "fitted_mean", "projected"):
            np.testing.assert_array_equal(p[k], blind[k])
        out = {"D": p["full"], "B": p["fitted_mean"], "C": p["projected"], "zero": np.zeros_like(y)}
        out["D_swap"], out["B_swap"] = out["D"][swap], out["B"][swap]
        typical = np.zeros_like(y)
        for person in np.unique(people):
            typical[people == person] = y[people != person].mean(axis=0)
        out["T"] = typical
        for k, v in out.items():
            per_layout.setdefault(k, []).append(((y - v) ** 2).mean(axis=(1, 2)))
    return {k: np.mean(v, axis=0) for k, v in per_layout.items()}


def person_mean(values, people):
    return np.array([values[people == p].mean() for p in np.unique(people)])


def summarize(mse, people):
    names = np.unique(people)
    draw = np.random.default_rng(2611).integers(len(names), size=(DRAWS, len(names)))
    out = {}
    for label, (worse, better) in CONTRASTS.items():
        by = person_mean(mse[worse] - mse[better], people)
        out[label] = {"estimate_hz2": float(by.mean()),
                      "ci95_people_hz2": np.quantile(by[draw].mean(axis=1), [.025, .975]).tolist(),
                      "by_person_hz2": dict(zip(map(str, names), by.tolist())),
                      "people_positive": int((by > 0).sum())}
    return out


def packet_check(path, data):
    """Correlate centred RMS traces with centred packet coverage and maximum gap in the same windows."""
    with np.load(path, allow_pickle=False) as raw:
        index = {e: i for i, e in enumerate(raw["event_id"])}
        rows = [index[e] for e in data["ids"]]
        coverage = raw["packet_coverage"][rows][:, :, :4].astype(float)
        gap = raw["max_gap_ms"][rows][:, :, :4].astype(float)
    centre = lambda a: a - a.mean(axis=2, keepdims=True)
    corr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return {"corr_trace_packet_coverage": corr(data["trace"], centre(coverage)),
            "corr_trace_max_gap": corr(data["trace"], centre(gap)),
            "centred_coverage_sd": float(centre(coverage).std()), "min_coverage": float(coverage.min())}


def main():
    if hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() != FROZEN_SHA:
        raise ValueError("Frozen round 17 snapshot changed.")
    frozen = json.loads(SNAPSHOT.read_text(encoding="utf8"))["bands"]
    official = json.loads((HERE / "results.json").read_text(encoding="utf8"))["bands"]
    result = {"frozen_snapshot_sha256": FROZEN_SHA, "bootstrap": {"unit": "person", "draws": DRAWS, "seed": 2611},
              "bands": {}}
    for band in ("60", "45"):
        params = fit_baseline(int(band), frozen[band]["source_state"])
        for batch, path in ROOM3.items():
            data = read_cohort(path, 4, int(band), eligible_windows=4)
            data = subset(data, np.flatnonzero(np.isin(data["person"], (7, 8, 9))))
            mse = event_mse(data, params)
            for mine, theirs in (("D", "full"), ("B", "fitted_mean"), ("C", "projected"), ("zero", "zero")):
                np.testing.assert_allclose(np.sqrt(person_mean(mse[mine], data["person"]).mean()),
                                           official[band][batch]["rmse_hz"][theirs], rtol=1e-10)
        panels = {}
        for name, path in ROOM1.items():
            data = read_cohort(path, 4, int(band), eligible_windows=4)
            mse = event_mse(data, params)
            contrasts = summarize(mse, data["person"])
            d, b = contrasts["D_vs_zero"]["estimate_hz2"], contrasts["B_vs_zero"]["estimate_hz2"]
            panels[name] = {"events": int(len(data["ids"])),
                            "events_by_person": {str(p): int((data["person"] == p).sum()) for p in np.unique(data["person"])},
                            "rmse_hz": {k: float(np.sqrt(person_mean(v, data["person"]).mean())) for k, v in mse.items()},
                            "B_share_of_D_gain_over_zero": b / d if d > 0 else None,
                            "contrasts": contrasts, "packet_check": packet_check(path, data)}
            print(f"[{band}] {name:20s} n={len(data['ids'])} B share={panels[name]['B_share_of_D_gain_over_zero']:.3f} "
                  f"D-B={contrasts['D_vs_B']['estimate_hz2']:+.3f} "
                  f"{np.round(contrasts['D_vs_B']['ci95_people_hz2'], 3).tolist()} "
                  f"{contrasts['D_vs_B']['people_positive']}/8", flush=True)
        result["bands"][band] = {"room3_reproduced_round19_rmse": True, "room1": panels}
    (HERE / "room1_common_check.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
