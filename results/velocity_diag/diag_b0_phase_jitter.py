"""Diagnostic B0: how noisy is raw MM-Fi CSI phase between consecutive packets, before and after
cross-antenna conjugate multiplication?  (Saved version of an earlier one-recording probe, E01 S01 A09:
single-antenna 2.11 rad, antenna pair (0,1) 0.24 rad.)

Per recording: H = 10^(dB/20) e^{j phase}, 2970 packets x 3 rx x 114 subcarriers.
  single antenna a : std over packets and subcarriers of angle(H_a[t+1] conj(H_a[t]))
  pair (a, b)      : same statistic for C = H_a conj(H_b)
Reference: a phase difference uniform on (-pi, pi] has std pi/sqrt(3) = 1.81 rad.
Low jitter after conjugate multiplication only shows the common per-packet offset cancels; it says nothing
about whether the remaining phase carries motion direction (that is diagnostic B).
"""
import json
import sys

import numpy as np

CACHE = r"D:\datasets\mmfi\readout_cache"
ENVS = ["E01", "E02", "E03", "E04"]
PAIRS = [(0, 1), (0, 2), (1, 2)]


def step_std(X):
    return float(np.angle(X[1:] * np.conj(X[:-1])).std())


def main():
    rows = []
    for e in ENVS:
        amp = np.load(f"{CACHE}\\{e}\\csi_amp.npy", mmap_mode="r")
        ph = np.load(f"{CACHE}\\{e}\\csi_phase.npy", mmap_mode="r")
        for s in range(amp.shape[0]):
            a = np.transpose(np.asarray(amp[s], np.float32), (0, 3, 1, 2)).reshape(2970, 3, 114)
            p = np.transpose(np.asarray(ph[s], np.float32), (0, 3, 1, 2)).reshape(2970, 3, 114)
            H = (10 ** (a / 20)) * np.exp(1j * p)
            r = {"env": e, "rec": s}
            for k in range(3):
                r[f"ant{k}"] = step_std(H[:, k])
            for (i, j) in PAIRS:
                r[f"pair{i}{j}"] = step_std(H[:, i] * np.conj(H[:, j]))
            rows.append(r)
    keys = [k for k in rows[0] if k.startswith(("ant", "pair"))]
    out = {"n_recordings": len(rows), "uniform_reference_rad": round(float(np.pi / np.sqrt(3)), 3), "summary": {}}
    for k in keys:
        v = np.array([r[k] for r in rows])
        out["summary"][k] = {"median": round(float(np.median(v)), 3),
                             "p10": round(float(np.percentile(v, 10)), 3),
                             "p90": round(float(np.percentile(v, 90)), 3)}
    out["by_env_median"] = {e: {k: round(float(np.median([r[k] for r in rows if r["env"] == e])), 3) for k in keys}
                            for e in ENVS}
    probe = next(r for r in rows if r["env"] == "E01" and r["rec"] == 8)
    out["earlier_probe_E01_rec8"] = {k: round(probe[k], 3) for k in keys}
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
