"""Active, unsigned Doppler observations of a constant-speed reflector on a rail.

The rail points along a known line of sight. Positive world velocity increases
target range. A monostatic head can translate along either laboratory axis.
All windows use the far-field, constant-bearing and constant-amplitude model.
"""

import numpy as np


FS_HZ = 512
N_SAMPLES = 128
WAVELENGTH_M = 299792458.0 / 24e9
PROBE_SPEED_MPS = 0.22
PROBE_COST = 0.08
PROBES = ("static", "x", "y")
DECISIONS = ("approach", "recede")
FREQ_HZ = np.fft.rfftfreq(N_SAMPLES, d=1.0 / FS_HZ)
_TIME_S = np.arange(N_SAMPLES) / FS_HZ
_HANN = np.hanning(N_SAMPLES)


def fold_spectrum(iq):
    """Hann-windowed spectral power, summing the ± bins at each frequency.

    A unit-amplitude tone on an FFT bin has unit peak power before folding.
    The zero and Nyquist bins appear only once. The last input axis is time.
    """
    iq = np.asarray(iq)
    if iq.shape[-1] != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} slow-time samples")
    power = np.abs(np.fft.fft(iq * _HANN, axis=-1) / _HANN.sum()) ** 2
    folded = power[..., :N_SAMPLES // 2 + 1].copy()
    folded[..., 1:-1] += power[..., :N_SAMPLES // 2:-1]
    return folded


def render_window(speed_mps, bearing_deg, target_phase, clutter_phase, noise,
                  *, clutter_amplitude=0.0, probes=PROBES):
    """Return (scene, mirror, probe, frequency) for one coherent window.

    Inputs supply a positive speed and two phases (radians) per scene and a
    circular complex noise vector per scene. Counterfactual probes share these
    draws. The approach twin conjugates the initial phases and noise. Both
    twins receive the same world-frame sensor-velocity phase ramp, including
    the stationary scatterer when present.
    """
    speed = np.asarray(speed_mps)
    radians = np.deg2rad(bearing_deg)
    target = np.exp(1j * (np.asarray(target_phase)[:, None]
                          + (4 * np.pi / WAVELENGTH_M) * speed[:, None] * _TIME_S))
    if clutter_amplitude:
        target += clutter_amplitude * np.exp(1j * np.asarray(clutter_phase)[:, None])
    noise = np.asarray(noise)
    if noise.shape != target.shape:
        raise ValueError("A complex noise vector is required per scene")
    projections = {"static": np.zeros_like(speed),
                   "x": PROBE_SPEED_MPS * np.cos(radians),
                   "y": PROBE_SPEED_MPS * np.sin(radians)}
    static = fold_spectrum(target + noise)
    spectra = np.empty((len(speed), 2, len(probes), len(FREQ_HZ)), dtype=np.float32)
    for i, key in enumerate(probes):
        if key == "static":
            # Folding a conjugated trace analytically yields the same array.
            spectra[:, :, i] = static[:, None]
            continue
        u = projections[key]
        rotation = np.exp((-4j * np.pi / WAVELENGTH_M) * u[:, None] * _TIME_S)
        spectra[:, 0, i] = fold_spectrum(target.conj() * rotation + noise.conj())
        spectra[:, 1, i] = fold_spectrum(target * rotation + noise)
        # Exact cardinal bearings produce a mathematically zero projection.
        orthogonal = np.abs(u) < 1e-14
        spectra[orthogonal, :, i] = static[orthogonal, None]
    return spectra


def _angles(rng, pairs, shifted):
    if not shifted:
        return rng.integers(2, size=pairs) * 90.0
    # Balance the two orientation families; for odd counts randomize the odd one.
    groups = (np.arange(pairs) + rng.integers(2)) % 2
    rng.shuffle(groups)
    angle = rng.uniform(4.0, 18.0, size=pairs)
    return np.where(groups == 0, angle, 90.0 - angle)


def generate_bank(seed, pairs, panel):
    """Sample paired scenes. Only observations chosen by the agent are revealed.

    first has shape (pairs, 2, 65); second has shape (pairs, 2, 3, 65).
    Mirror order is approach, recede. Probe order is static, x, y.
    Angle, positive speed and SNR are also returned for experiment auditing.
    Public policy observations expose only the angle and selected spectra.
    """
    if panel not in ("train", "matched", "shift", "clutter"):
        raise ValueError(f"Unknown panel {panel!r}")
    if pairs < 1:
        raise ValueError("At least one scene pair is required")
    rng = np.random.default_rng(seed)
    shifted = panel in ("shift", "clutter")
    bearing = _angles(rng, pairs, shifted)
    speed = rng.uniform(0.12, 0.25, pairs) if shifted else rng.uniform(0.26, 0.85, pairs)
    snr = rng.uniform(-11.0, -4.0, pairs) if shifted else rng.uniform(-9.0, 3.0, pairs)
    first = np.empty((pairs, 2, len(FREQ_HZ)), dtype=np.float32)
    second = np.empty((pairs, 2, len(PROBES), len(FREQ_HZ)), dtype=np.float32)
    clutter_amplitude = 1.3 if panel == "clutter" else 0.0
    for start in range(0, pairs, 256):
        stop = min(start + 256, pairs)
        sl = slice(start, stop)
        n = stop - start
        # Unit target power divided by complex noise power equals linear SNR.
        sigma = np.sqrt(0.5 * 10 ** (-snr[sl] / 10))[:, None]
        for initial in (True, False):
            phase = rng.uniform(-np.pi, np.pi, (2, n))
            noise = sigma * (rng.normal(size=(n, N_SAMPLES))
                             + 1j * rng.normal(size=(n, N_SAMPLES)))
            probes = ("static",) if initial else PROBES
            obs = render_window(speed[sl], bearing[sl], *phase, noise,
                                clutter_amplitude=clutter_amplitude, probes=probes)
            if initial:
                first[sl] = obs[:, :, 0]
            else:
                second[sl] = obs
    return {"first": first, "second": second, "bearing_deg": bearing,
            "speed_mps": speed, "snr_db": snr}


class ActiveDopplerEnv:
    """Finite-horizon interaction with an RF scene bank, using only NumPy."""

    def __init__(self, bank, seed=0):
        self._bank = bank
        self._rng = np.random.default_rng(seed)
        self._done = True

    def reset(self, pair=None, sign_index=None):
        """Draw a scene and direction; optional indices replay a specific case."""
        n = len(self._bank["first"])
        self._pair = int(self._rng.integers(n) if pair is None else pair)
        self._sign = int(self._rng.integers(2) if sign_index is None else sign_index)
        if not 0 <= self._pair < n or self._sign not in (0, 1):
            raise ValueError("Invalid scene or mirror index")
        self._probe = None
        self._done = False
        return self._observation(self._bank["first"][self._pair, self._sign])

    def _observation(self, spectrum):
        return {"bearing_deg": float(self._bank["bearing_deg"][self._pair]),
                "spectrum": spectrum.copy(), "probe": self._probe}

    def step(self, action):
        """Return observation, reward and termination for a string action."""
        if self._done:
            raise RuntimeError("Reset before stepping a completed episode")
        if action in DECISIONS:
            self._done = True
            return None, (1.0 if action == DECISIONS[self._sign] else -1.0), True
        if action not in PROBES or self._probe is not None:
            raise ValueError("Choose a direction or take one optional probe before deciding")
        self._probe = action
        spec = self._bank["second"][self._pair, self._sign, PROBES.index(action)]
        return self._observation(spec), -PROBE_COST, False
