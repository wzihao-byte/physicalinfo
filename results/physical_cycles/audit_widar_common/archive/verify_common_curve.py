"""Independent check: does round 19's one-dimensional common curve also explain the
three-to-three gain on the larger Room 1 panels (8 people), and is the curve tied to
packet coverage rather than motion?  Reads project caches; writes only to the scratchpad.

Methods (all frozen from the round 17 snapshot, source templates removed):
  D = K X           three open links' centred traces through the frozen PPCA map
  B = b * q         q = mean of the open links divided by source scales, b fitted on source
  C = K (s_o * q)   frozen K fed only the common part
  T = typical       leave-one-person-out mean hidden-link trace of the same target panel
                    (uses target-room labels; descriptive only)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"C:\Users\howie\Desktop\physicalinfo")
sys.path.insert(0, str(ROOT))
from rfread.widar_common_motion import fit_baseline, predictions  # noqa: E402
from rfread.widar_latent_traces import read_cohort  # noqa: E402

R = ROOT / "results" / "physical_cycles"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
SNAP = json.loads((R / "17" / "calibration.json").read_text(encoding="utf8"))["bands"]
PANELS = {
    "room1_seen_pushpull_sweep": R / "13" / "room1panel.npz",
    "room1_clap": R / "15" / "room1clap.npz",
    "room1_slide": R / "16" / "room1slide.npz",
    "room1_drawo": R / "17" / "room1drawo.npz",
    "room3_drawo_rep12": R / "18" / "room3drawo.npz",
    "room3_drawo_rep34": R / "19" / "room3_repeat34.npz",
}
DRAWS = 20000


def per_event(data, params):
    scale = np.asarray(params["source_sd_hz"])
    trace, swap, people = data["trace"], data["swap"], data["person"]
    acc = {}
    for layout in params["layouts"]:
        h = layout["held"]
        y = trace[:, h]
        p = predictions(trace, scale, layout)
        p = {"D": p["full"], "B": p["fitted_mean"], "C": p["projected"], "raw_mean": p["raw_mean"]}
        typical = np.zeros_like(y)
        for person in np.unique(people):
            other = people != person
            typical[people == person] = y[other].mean(axis=0)
        p["T_loo_typical"] = typical
        p["zero"] = np.zeros_like(y)
        for k in ("D", "B"):
            p[k + "_swap"] = p[k][swap]
        for k, v in p.items():
            acc.setdefault(k, []).append(((y - v) ** 2).mean(axis=(1, 2)))
    return {k: np.mean(v, axis=0) for k, v in acc.items()}


def person_boot(mse, people, pairs):
    names = np.unique(people)
    rng = np.random.default_rng(2611)
    draw = rng.integers(len(names), size=(DRAWS, len(names)))
    out = {}
    for label, (worse, better) in pairs.items():
        diff = mse[worse] - mse[better]
        by = np.array([diff[people == n].mean() for n in names])
        out[label] = {"estimate": float(by.mean()),
                      "ci95_people": np.quantile(by[draw].mean(axis=1), [.025, .975]).tolist(),
                      "by_person": dict(zip(map(str, names), np.round(by, 3).tolist())),
                      "n_people_positive": int((by > 0).sum()), "n_people": len(names)}
    return out


def coverage_check(path, data, band):
    """Correlate centred RMS traces with centred packet coverage / max gap in the same windows."""
    with np.load(path, allow_pickle=False) as raw:
        ids = {e: i for i, e in enumerate(raw["event_id"])}
        rows = [ids[e] for e in data["ids"]]
        cov = raw["packet_coverage"][rows][:, :, :4].astype(float)
        gap = raw["max_gap_ms"][rows][:, :, :4].astype(float)
        power = raw["power"][rows][:, :, :4, :].astype(float)
        freq = raw["freq_hz"].astype(float)
    keep = np.abs(freq) <= band
    pw = np.maximum(power[..., keep], 0)
    pw = pw / pw.sum(-1, keepdims=True)
    f = freq[keep]
    motion_fraction = pw[..., np.abs(f) >= 5].sum(-1)  # in-band power share away from DC
    c = lambda a: a - a.mean(axis=2, keepdims=True)
    y = data["trace"]
    r = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    q_all = (y / y.std(axis=(0, 2), keepdims=True)).mean(axis=1)
    return {"corr_trace_vs_packet_coverage": r(y, c(cov)),
            "corr_trace_vs_max_gap": r(y, c(gap)),
            "corr_trace_vs_offDC_power_share": r(y, c(motion_fraction)),
            "corr_common6_vs_mean_coverage": r(q_all, c(cov).mean(axis=1)),
            "coverage_centered_sd": float(c(cov).std()), "coverage_min": float(cov.min())}


results = {}
for band in ("60", "45"):
    params = fit_baseline(int(band), SNAP[band]["source_state"])
    for name, path in PANELS.items():
        data = read_cohort(path, 4, int(band), eligible_windows=4)
        if name.startswith("room3"):
            keep = np.isin(data["person"], (7, 8, 9))
            from rfread.widar_draw_rooms import subset  # noqa: E402
            data = subset(data, np.flatnonzero(keep))
        mse = per_event(data, params)
        names = np.unique(data["person"])
        pm = {k: float(np.mean([v[data["person"] == n].mean() for n in names])) for k, v in mse.items()}
        pairs = {"D_vs_zero": ("zero", "D"), "B_vs_zero": ("zero", "B"), "D_vs_B": ("B", "D"),
                 "D_vs_C": ("C", "D"), "B_vs_Bswap": ("B_swap", "B"), "D_vs_Dswap": ("D_swap", "D"),
                 "D_vs_Tloo": ("T_loo_typical", "D"), "B_vs_Tloo": ("T_loo_typical", "B"),
                 "Tloo_vs_zero": ("zero", "T_loo_typical")}
        boot = person_boot(mse, data["person"], pairs)
        gz, dz = boot["B_vs_zero"]["estimate"], boot["D_vs_zero"]["estimate"]
        rec = {"events": int(len(data["ids"])), "people": names.tolist(),
               "rmse_hz": {k: float(np.sqrt(v)) for k, v in pm.items()}, "contrasts_hz2": boot,
               "B_share_of_D_gain_over_zero": gz / dz if dz > 0 else None}
        if band == "60":
            rec["coverage_check"] = coverage_check(path, data, int(band))
        results[f"{band}/{name}"] = rec
        print(f"[{band}] {name:28s} n={rec['events']:3d} ppl={len(names)} "
              f"RMSE zero={rec['rmse_hz']['zero']:.3f} B={rec['rmse_hz']['B']:.3f} D={rec['rmse_hz']['D']:.3f} "
              f"T={rec['rmse_hz']['T_loo_typical']:.3f} | D-B={boot['D_vs_B']['estimate']:+.3f} "
              f"{np.round(boot['D_vs_B']['ci95_people'], 3).tolist()} pos={boot['D_vs_B']['n_people_positive']}/{len(names)} "
              f"| B/D gain={rec['B_share_of_D_gain_over_zero'] if rec['B_share_of_D_gain_over_zero'] is None else round(rec['B_share_of_D_gain_over_zero'], 3)} "
              f"| B-swap={boot['B_vs_Bswap']['estimate']:+.3f} {np.round(boot['B_vs_Bswap']['ci95_people'], 3).tolist()}", flush=True)
        if band == "60":
            print("      coverage:", {k: round(v, 3) for k, v in rec["coverage_check"].items()}, flush=True)

(OUT / "common_curve_check.json").write_text(json.dumps(results, indent=2), encoding="utf8")
