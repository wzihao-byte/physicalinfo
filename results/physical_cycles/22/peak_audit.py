"""Post-score attribution of observed spectral peaks, restricted to the paired shift/stress panels."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from rfread.active_doppler_env import FREQ_HZ, PROBE_SPEED_MPS, WAVELENGTH_M, generate_bank
from rfread.widar_fixed_term import write_json


def tally(observed_hz, target_hz, stationary_hz):
    bin_hz = FREQ_HZ[1] - FREQ_HZ[0]
    target = np.abs(observed_hz - target_hz) <= bin_hz
    stationary = np.abs(observed_hz - stationary_hz) <= bin_hz
    return np.array([(target & ~stationary).sum(), (stationary & ~target).sum(),
                     (target & stationary).sum(), (~target & ~stationary).sum()])


def run():
    out = {}
    for panel in ("shift", "clutter"):
        counts = np.zeros((2, 4), dtype=int)
        for seed in range(223000, 223032):
            bank = generate_bank(seed, 128, panel)
            angle = np.deg2rad(bank["bearing_deg"])
            v = bank["speed_mps"][:, None] * np.array([-1, 1])
            projection = PROBE_SPEED_MPS * np.maximum(np.cos(angle), np.sin(angle))[:, None]
            cmd = np.where(bank["bearing_deg"] <= 45, 1, 2)
            moving = bank["second"][np.arange(len(cmd))[:, None], np.arange(2)[None, :], cmd[:, None]]
            for i, (spectrum, u) in enumerate(((bank["first"], 0), (moving, projection))):
                peak = FREQ_HZ[spectrum.argmax(axis=-1)]
                counts[i] += tally(peak, 2*np.abs(v-u)/WAVELENGTH_M, 2*np.abs(u)/WAVELENGTH_M)
        out[panel] = {k: v.tolist() for k, v in zip(("static", "moving"), counts)}
    write_json(HERE / "peak_audit.json", {"status": "post-score descriptive audit", "tolerance_hz": 4,
                                          "categories": ["target_only", "stationary_only", "both", "neither"],
                                          "panels": out})


if __name__ == "__main__":
    run()
