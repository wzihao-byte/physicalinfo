"""Hand-crafted radar baselines under the exact round-1 readout (same folds, templates, inner CV)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\Users\howie\Desktop\physicalinfo")
from rfread.physical_cycle import summarize  # noqa: E402
from rfread.physical_cycle_metrics import paired  # noqa: E402
from rfread.physical_probe import FoldReadout  # noqa: E402

ROOT = Path(r"C:\Users\howie\Desktop\physicalinfo")
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
with np.load(ROOT / "results" / "p0prime" / "prep.npz") as a:
    prep = dict(a)
names = ["vr_change", "vr_mean", "speed"]
y = prep["Y"][:, [list(prep["names"]).index(n) for n in names]]
D, A = prep["D"].astype(np.float32), prep["A"].astype(np.float32)
features = {
    "D4": D.reshape(-1, 4, 5).mean(2),
    "D20": D,
    "D20_A20": np.concatenate([D, A], 1),
}
rows = {k: [] for k in features}
for fold in range(5):
    reader = FoldReadout(prep, y, fold, ("C", "CP"), "cuda")
    for k, f in features.items():
        rows[k].append({"condition": k, "scores": {k: reader.evaluate(f)}})
    print("fold", fold, flush=True)
summary = {k: summarize(v) for k, v in rows.items()}
(OUT / "handcrafted_summary.json").write_text(json.dumps({"targets": names, "results": summary}), encoding="utf-8")

enc = json.loads((ROOT / "results/physical_cycles/01/summary_ce_s0.json").read_text(encoding="utf-8"))["results"]["clean"]
for k in features:
    for t in ("C", "CP"):
        r = summary[k][f"{k}/{t}"]
        print(f"{k:8s} {t:2s} R2 vr_change={r['r2_conditional'][0]:.3f} vr_mean={r['r2_conditional'][1]:.3f} speed={r['r2_conditional'][2]:.3f}")
print()
for feat in ("g4", "t4", "h"):
    for t in ("C", "CP"):
        res = paired(summary["D20_A20"][f"D20_A20/{t}"]["subjects"], enc[f"{feat}/{t}"]["subjects"], [0])
        print(f"vr_change {t:2s}: encoder {feat} R2={res['right_r2']:.3f} vs D20+A20 R2={res['left_r2']:.3f}; "
              f"encoder minus hand = {res['right_minus_left_r2']:+.3f} CI {np.round(res['right_minus_left_r2_ci95'], 3).tolist()}")
