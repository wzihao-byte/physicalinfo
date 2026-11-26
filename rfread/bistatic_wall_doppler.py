"""Paired intervention on link-specific Doppler in the presence of a wall echo."""

import json

import numpy as np

from .active_doppler_env import FS_HZ, N_SAMPLES, WAVELENGTH_M
from .operanet_observations import sha256_file
from .widar_fixed_term import RESULTS

OUT = RESULTS / "28"
C_MPS = 299792458.0
SEEDS = np.arange(28000, 28032)
N_SCENES = 128
TIMES = (np.arange(N_SAMPLES) - (N_SAMPLES - 1) / 2) / FS_HZ
FREQ = np.fft.fftfreq(N_SAMPLES, 1 / FS_HZ)
IN_BAND = (abs(FREQ) >= 4) & (abs(FREQ) <= 240)
HANN = np.hanning(N_SAMPLES)
CONDITIONS = ("direct", "wall", "gate20", "gate600")
DIRECTIONS = np.array([1, -1])


def lengths(position, tx, rx):
    """Total path length for each receiver at the given scene positions."""
    return (np.linalg.norm(position - tx, axis=-1)[..., None] +
            np.linalg.norm(position[..., None, :] - rx, axis=-1))


def gradient(center, tx, rx):
    from_tx = center - tx
    from_rx = center[:, None] - rx
    return (from_tx / np.linalg.norm(from_tx, axis=-1, keepdims=True))[:, None] + (
        from_rx / np.linalg.norm(from_rx, axis=-1, keepdims=True))


def feature_spectra(iq):
    power = abs(np.fft.fft(iq * HANN, axis=-1))**2 / HANN.sum()**2
    band = power[..., IN_BAND]
    freq = FREQ[IN_BAND]
    moment = (band @ freq) / band.sum(axis=-1)
    peak = freq[np.argmax(band, axis=-1)]
    half = N_SAMPLES // 2
    folded = power[..., 1:half] + power[..., :half:-1]
    return moment, peak, float(np.max(abs(folded[:, 0] - folded[:, 1])))


def trial_bank(seed):
    rng = np.random.default_rng(seed)
    tx = rng.uniform([-1.4, 3.0], [1.4, 4.3])
    rx = rng.uniform([[-5, .5], [3, .5], [-3, .15]], [[-3, 4], [5, 4], [3, .6]])
    wall_tx = tx * [1, -1]
    center = rng.uniform([-1.5, .75], [1.5, 2.25], size=(N_SCENES, 2))
    speed = rng.uniform(.30, 1.40, size=N_SCENES)
    angle = rng.uniform(0, 2 * np.pi, size=N_SCENES)
    velocity = speed[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    moving = DIRECTIONS[None, :, None] * velocity[:, None]
    position = center[:, None, None] + TIMES[None, None, :, None] * moving[:, :, None]
    direct = lengths(position, tx, rx)
    wall = lengths(position, wall_tx, rx)
    direct_center = lengths(center, tx, rx)[:, None, None]
    wall_center = lengths(center, wall_tx, rx)[:, None, None]
    duration = TIMES[-1] - TIMES[0]
    direct_freq = (direct[:, :, -1] - direct[:, :, 0]) / (duration * WAVELENGTH_M)
    wall_freq = (wall[:, :, -1] - wall[:, :, 0]) / (duration * WAVELENGTH_M)
    labels = direct_freq > 0
    mixed = labels[:, 0].any(axis=1) & (~labels[:, 0]).any(axis=1)
    eligible = mixed & (abs(direct_freq[:, 0]) >= 8).all(axis=1)
    geom = gradient(center, tx, rx)
    smin = np.linalg.svd(geom, compute_uv=False)[:, -1]
    vector_ok = eligible & (smin >= .5)
    snr = rng.uniform(-8, 0, size=N_SCENES)
    sigma = np.sqrt(.5 * 10**(-snr / 10))[:, None, None]
    noise = sigma * (rng.normal(size=(N_SCENES, N_SAMPLES, 3)) +
                     1j * rng.normal(size=(N_SCENES, N_SAMPLES, 3)))
    paired_noise = np.stack((noise, noise[:, ::-1]), axis=1)
    initial_target = rng.uniform(-np.pi, np.pi, size=(N_SCENES, 1, 1, 3))
    initial_wall = rng.uniform(-np.pi, np.pi, size=(N_SCENES, 1, 1, 3))
    echo_amplitude = rng.uniform(1.6, 2.4, size=(N_SCENES, 1, 1, 3))
    target_signal = np.exp(1j * (initial_target + (2 * np.pi / WAVELENGTH_M) * (direct - direct_center)))
    echo_signal = echo_amplitude * np.exp(1j * (initial_wall + (2 * np.pi / WAVELENGTH_M) * (wall - wall_center)))
    archive = {"tx": tx, "rx": rx, "center": center, "velocity": moving, "eligible": eligible,
               "vector_ok": vector_ok, "geometry": geom, "smin": smin, "direct_hz": direct_freq,
               "wall_hz": wall_freq, "snr_db": snr, "echo_amplitude": echo_amplitude[:, 0, 0],
               "delay_separation_m": (wall_center - direct_center)[:, 0, 0]}
    mirror_error = {}
    for name, bandwidth in (("direct", None), ("wall", None), ("gate20", 20e6), ("gate600", 600e6)):
        target, echo = target_signal, echo_signal
        if bandwidth is not None:
            target = target * np.sinc(bandwidth * (direct - direct_center) / C_MPS)
            echo = echo * np.sinc(bandwidth * (wall - direct_center) / C_MPS)
        wave = (target if name == "direct" else target + echo) + paired_noise
        moment, peak, mirror_error[name] = feature_spectra(np.moveaxis(wave, 2, -1))
        archive[f"{name}_moment_hz"] = moment
        archive[f"{name}_peak_hz"] = peak
        if name != "direct":
            archive[f"{name}_echo_relative_power"] = (np.mean(abs(echo)**2, axis=2) /
                                                        np.mean(abs(target)**2, axis=2))
    return archive, mirror_error


def predict_speed(geometry, hz):
    inverse = np.linalg.pinv(geometry)
    return WAVELENGTH_M * np.einsum("ndc,ntc->ntd", inverse, hz)


def score_bank(bank):
    select = bank["eligible"]
    true = bank["direct_hz"][select] > 0
    results = {}
    for name in CONDITIONS:
        frequency = bank[f"{name}_moment_hz"][select]
        peak = bank[f"{name}_peak_hz"][select]
        control = np.broadcast_to(frequency.mean(axis=-1, keepdims=True), frequency.shape)
        comparisons = {"linked": frequency, "cycle": np.roll(frequency, 1, axis=-1), "mean": control,
                       "folded": np.zeros_like(frequency), "masked": np.zeros_like(frequency), "peak": peak}
        results[name] = {}
        for method, scores in comparisons.items():
            hits = (scores >= 0) == true
            results[name][method] = {"link_hit": float(hits.mean()), "all_links_hit": float(hits.all(axis=-1).mean())}
    return results


def vector_stats(data, indices):
    take = data["vector_ok"][indices]
    wanted = data["velocity"][indices][take]
    geom = data["geometry"][indices][take]
    truth_speed = np.linalg.norm(wanted, axis=-1)
    summary = {}
    for condition in CONDITIONS:
        frequencies = data[f"{condition}_moment_hz"][indices][take]
        vector = predict_speed(geom, frequencies)
        errors = vector - wanted
        mse = np.sum(errors**2, axis=-1)
        denominator = np.linalg.norm(vector, axis=-1) * truth_speed
        cos_sim = np.divide(np.sum(vector * wanted, axis=-1), denominator,
                            out=np.zeros_like(denominator), where=denominator > 0)
        angles = np.rad2deg(np.arccos(np.clip(cos_sim, -1, 1)))
        # Equal weight between layouts for RMSE, pooled median over scored angles.
        layout_idx = np.nonzero(take)[0]
        means = [mse[layout_idx == idx].mean() for idx in np.unique(layout_idx)]
        summary[condition] = {"rmse_mps": float(np.sqrt(np.mean(means))),
                              "median_angle_error_deg": float(np.median(angles))}
    return summary


def paired_interval(values, draws):
    return [float(values.mean()), *np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist()]


def main():
    digest = sha256_file(OUT / "protocol.md")
    if digest != (OUT / "protocol.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Protocol digest mismatch")
    records, mirror = zip(*(trial_bank(seed) for seed in SEEDS))
    data = {key: np.stack([bank[key] for bank in records]) for key in records[0]}
    layout_cover = data["eligible"].sum(axis=1)
    use = np.flatnonzero(layout_cover > 0)
    per_layout = [score_bank(records[i]) for i in use]
    draws = np.random.default_rng(28090).integers(len(use), size=(10000, len(use)))
    vector = {condition: {method: {metric: np.array([x[condition][method][metric] for x in per_layout])
                                   for metric in per_layout[0][condition][method]}
                          for method in per_layout[0][condition]} for condition in CONDITIONS}
    metrics = {condition: {method: {metric: paired_interval(values, draws) for metric, values in method_v.items()}
                           for method, method_v in cond_v.items()} for condition, cond_v in vector.items()}
    linked = {k: v["linked"]["link_hit"] for k, v in vector.items()}
    contrasts = {
        "direct_correct_minus_cycle": linked["direct"] - vector["direct"]["cycle"]["link_hit"],
        "direct_minus_wall": linked["direct"] - linked["wall"],
        "gate600_minus_wall": linked["gate600"] - linked["wall"],
        "gate600_correct_minus_cycle": linked["gate600"] - vector["gate600"]["cycle"]["link_hit"],
        "gate20_minus_wall": linked["gate20"] - linked["wall"],
        "wall_correct_minus_cycle": linked["wall"] - vector["wall"]["cycle"]["link_hit"],
    }
    contrast_summary = {name: paired_interval(value, draws) for name, value in contrasts.items()}
    select = data["eligible"]
    direct_positive = data["direct_hz"][select] > 0
    wall_positive = data["wall_hz"][select] > 0
    same_sign = direct_positive == wall_positive
    # Descriptive check on why the primary result differed from the stated prediction.
    echo_sign_audit = {}
    for name, group in (("same", same_sign), ("opposite", ~same_sign)):
        echo_sign_audit[name] = {
            "link_trials": int(group.sum()),
            "hit_rate": {
                cond: {feature: float(((data[f"{cond}_{feature}_hz"][select] >= 0)
                                        == direct_positive)[group].mean())
                       for feature in ("moment", "peak")}
                for cond in CONDITIONS
            },
        }
    stats = {
        "layout_count": len(SEEDS), "scored_layout_count": len(use),
        "layout_seed": SEEDS.tolist(), "candidate_pairs_by_layout": [N_SCENES] * len(SEEDS),
        "eligible_pairs_by_layout": layout_cover.tolist(), "layout_scores": per_layout,
        "eligible_pairs": int(select.sum()), "velocity_eligible_pairs": int(data["vector_ok"].sum()),
        "max_fold_power_pair_error": {key: max(row[key] for row in mirror) for key in CONDITIONS},
        "condition_metrics": metrics, "paired_contrasts": contrast_summary,
        "speed_vector": vector_stats(data, use),
        "echo_to_target_power_p50": {cond: float(np.median(data[f"{cond}_echo_relative_power"][select]))
                                     for cond in ("wall", "gate20", "gate600")},
        "delay_separation_m_p10_p50_p90": np.quantile(data["delay_separation_m"][select], [.1, .5, .9]).tolist(),
        "direct_vs_wall_sign_agreement": float(
            ((data["direct_hz"][select] > 0) == (data["wall_hz"][select] > 0)).mean()),
        "descriptive_echo_sign_audit": echo_sign_audit,
        "primary_gate_passed": all(contrast_summary[name][1] > 0 for name in
                                  ("direct_correct_minus_cycle", "direct_minus_wall", "gate600_minus_wall",
                                   "gate600_correct_minus_cycle")),
    }
    np.savez_compressed(OUT / "trials.npz", layout_seed=SEEDS, **data)
    results = {"protocol_sha256": digest, "trials_sha256": sha256_file(OUT / "trials.npz"), **stats}
    (OUT / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Eligible pairs:", stats["eligible_pairs"], "Passed:", stats["primary_gate_passed"])
    for condition in CONDITIONS:
        print(condition, metrics[condition]["linked"], stats["speed_vector"][condition])


if __name__ == "__main__":
    main()
