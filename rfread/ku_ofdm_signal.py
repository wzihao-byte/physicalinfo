"""Recover KU OFDM channel responses and reference each link to its empty-scene peak."""

from dataclasses import dataclass

import numpy as np
from scipy import fft
from scipy.constants import speed_of_light


TX_IDS = ("tx:usrp_n321_1:0", "tx:usrp_n321_1:1")
RX_IDS = ("rx:usrp_n321_1:0", "rx:usrp_n321_1:1", "rx:usrp_n321_2:0", "rx:usrp_n321_2:1")
SAMPLE_RATE_HZ = 245_760_000
SYMBOL_COUNT = 64
FFT_SIZE = 8192
CYCLIC_PREFIX = 1024
SEQUENCE_SAMPLES = 18_432
DISCARDED_SYMBOLS = 2
PRE_PILOT_GAP = 9216
SPACING_HZ = SAMPLE_RATE_HZ / FFT_SIZE
ACTIVE_SIGNED_BINS = np.r_[np.arange(-3300, 0), np.arange(1, 3301)]
FREQUENCY_HZ = ACTIVE_SIGNED_BINS * SPACING_HZ
OVERSAMPLING = 4
DELAY_FFT_SIZE = OVERSAMPLING * FFT_SIZE
PATH_STEP_M = speed_of_light / (SAMPLE_RATE_HZ * OVERSAMPLING)
ANCHOR_WINDOW_M = 64.
ALIGN_WINDOW_M = 1.50
MIN_GAIN_FRACTION = .10
HANN = np.hanning(len(FREQUENCY_HZ))
HANN /= HANN.sum()


@dataclass(frozen=True)
class Pilot:
    """Reference transmit spectra indexed by transmitter and shifted active bin."""

    spectrum: np.ndarray
    f_hz: np.ndarray
    active_bins: np.ndarray


@dataclass(frozen=True)
class AlignedCFR:
    """Normalized mean with per-symbol propagation-reference diagnostics."""

    mean: np.ndarray
    peak_m: np.ndarray
    shift_m: np.ndarray
    gain: np.ndarray
    gain_fraction: np.ndarray
    valid: np.ndarray

    @property
    def valid_fraction(self):
        return self.valid.mean(axis=1)


def load_pilot(path):
    """Read and verify the known transmitted pilot; this file contains no receive IQ."""
    with np.load(path, allow_pickle=False) as data:
        tx_ids = data["tx_stream_ids"].tolist()
        reference = data["tx_frequency_reference"]
        time = data["tx_time_domain_symbol"]
        mask = data["subcarrier_mask"]
    bins = ACTIVE_SIGNED_BINS + FFT_SIZE // 2
    valid_mask = np.zeros(FFT_SIZE, dtype=bool)
    valid_mask[bins] = True
    if (
        tuple(tx_ids) != TX_IDS or reference.shape != (len(TX_IDS), FFT_SIZE)
        or time.shape != (len(TX_IDS), FFT_SIZE + CYCLIC_PREFIX)
        or mask.dtype != np.dtype(bool) or not np.array_equal(mask, valid_mask)
        or not np.array_equal(reference != 0., np.broadcast_to(valid_mask, reference.shape))
        or not np.isfinite(time).all() or not np.isfinite(reference).all()
    ):
        raise ValueError("Unexpected transmit pilot layout, active mask, or stream identifiers")
    reconstruction = fft.fftshift(fft.fft(time[:, CYCLIC_PREFIX:], axis=-1), axes=-1)
    if np.linalg.norm(reconstruction - reference) > 5e-6 * np.linalg.norm(reference):
        raise ValueError("Stored pilot reference differs from the shifted FFT of the CP-free pilot")
    return Pilot(reference[:, bins], FREQUENCY_HZ.copy(), bins.copy())


def _tx_index(tx):
    if isinstance(tx, str) and tx in TX_IDS:
        return TX_IDS.index(tx)
    if isinstance(tx, (int, np.integer)) and not isinstance(tx, (bool, np.bool_)) and 0 <= tx < len(TX_IDS):
        return int(tx)
    raise ValueError("tx must identify one of the two published transmit streams")


def _field(frame, name, *aliases):
    for key in (name, *aliases):
        if key in frame:
            return frame[key]
    raise ValueError(f"Missing frame metadata field: {name}")


def _stream_ids(array):
    ids = np.atleast_1d(array)
    if ids.ndim != 1 or ids.dtype.kind not in "US":
        raise ValueError("Stream IDs must be a one-dimensional string array")
    return tuple(ids.astype(str).tolist())


def _verify_frame_metadata(frame, index, expected_ticks):
    receivers = _field(frame, "rx_stream_ids", "receive_stream_ids", "rx_ids")
    transmitter = _field(frame, "active_tx_stream_ids", "tx_stream_ids", "active_tx_stream_id", "tx_stream_id")
    if _stream_ids(receivers) != RX_IDS or _stream_ids(transmitter) != (TX_IDS[index],):
        raise ValueError("RX channel order or active transmitter differs from the locked run record")
    rate = _field(frame, "sample_rate_hz", "sample_rate_sps", "sample_rate", "rx_sample_rate_hz")
    if rate.size != 1 or float(rate.item()) != SAMPLE_RATE_HZ:
        raise ValueError("The frame sample rate differs from the 245.76 MHz pilot")
    ticks = _field(frame, "rx_start_ticks")
    if ticks.shape != (len(RX_IDS),) or ticks.dtype.kind not in "iu" or (ticks != ticks[0]).any() or ticks[0] < 0:
        raise ValueError("The receiver start ticks must agree within a frame")
    if expected_ticks is not None:
        expected = np.asarray(expected_ticks)
        if expected.shape not in ((), ticks.shape) or expected.dtype.kind not in "iu" or not np.all(ticks == expected):
            raise ValueError("The recorded start ticks differ from the frozen run entry")

    offsets = _field(frame, "pilot_sample_offsets")
    scheduled = (DISCARDED_SYMBOLS + np.arange(SYMBOL_COUNT)) * SEQUENCE_SAMPLES + PRE_PILOT_GAP + CYCLIC_PREFIX
    if offsets.shape != scheduled.shape or offsets.dtype.kind not in "iu" or not np.array_equal(offsets, scheduled):
        raise ValueError("The recorded symbol offsets disagree with the published pilot burst schedule")


def cfr(path, pilot_data, tx, expected_ticks=None):
    """Return the complex receiver × pilot symbol × active tone CFR and baseband Hz."""
    index = _tx_index(tx)
    if not isinstance(pilot_data, Pilot):
        raise TypeError("pilot_data must be prepared by load_pilot")
    with np.load(path, allow_pickle=False) as frame:
        _verify_frame_metadata(frame, index, expected_ticks)
        iq = frame["iq"]
    if iq.shape != (len(RX_IDS), SYMBOL_COUNT, FFT_SIZE) or iq.dtype != np.dtype("complex64"):
        raise ValueError("Unexpected cropped receive IQ shape or dtype")
    if not np.isfinite(iq).all():
        raise ValueError("Receive IQ contains non-finite samples")
    transformed = fft.fftshift(fft.fft(iq, axis=-1, overwrite_x=True), axes=-1)
    return transformed[..., pilot_data.active_bins] / pilot_data.spectrum[index], pilot_data.f_hz.copy()


def _check_frequencies(f_hz):
    f_hz = np.asarray(f_hz, dtype=float)
    if not np.array_equal(f_hz, FREQUENCY_HZ):
        raise ValueError("Expected the 6,600 native active OFDM tones in shifted order")
    return f_hz


def _check_frame_response(h):
    h = np.asarray(h)
    if h.shape != (len(RX_IDS), SYMBOL_COUNT, len(FREQUENCY_HZ)) or not np.iscomplexobj(h):
        raise ValueError("Expected complex CFR indexed by 4 receivers, 64 pilot symbols and 6,600 tones")
    if not np.isfinite(h).all():
        raise ValueError("CFR contains non-finite samples")
    return h


def _fft_reference(h):
    """Hann matched filter on the complete signed-bin grid, including a zero DC."""
    spectrum = np.zeros((*h.shape[:-1], DELAY_FFT_SIZE), dtype=h.dtype)
    spectrum[..., ACTIVE_SIGNED_BINS % DELAY_FFT_SIZE] = h * HANN
    return fft.ifft(spectrum, axis=-1, overwrite_x=True) * DELAY_FFT_SIZE


def _delay_bins(anchor_m, half_width_m):
    low = int(np.ceil((anchor_m - half_width_m) / PATH_STEP_M))
    high = int(np.floor((anchor_m + half_width_m) / PATH_STEP_M))
    # Do not search the neighbors; retain them to distinguish local maxima from window edges.
    return np.arange(low - 1, high + 2)


def _refine_power_peak(powers, bins):
    """Parabolically refine a local maximum, retaining an explicit boundary check."""
    at = np.argmax(powers[..., 1:-1], axis=-1)[..., None] + 1
    before, center, after = (
        np.take_along_axis(powers, at + step, axis=-1)[..., 0] for step in (-1, 0, 1)
    )
    curvature = before - 2. * center + after
    is_peak = (center > 0.) & (center >= before) & (center >= after) & (curvature < 0.)
    fraction = np.divide(
        .5 * (before - after), curvature, out=np.zeros_like(curvature), where=is_peak
    )
    location = (bins[at[..., 0]] + np.clip(fraction, -.5, .5)) * PATH_STEP_M
    return location, is_peak


def find_anchors(empty_cfrs, f_hz):
    """Return one signed, full-path reference peak per receiver from empty CFRs only."""
    _check_frequencies(f_hz)
    if isinstance(empty_cfrs, np.ndarray) and empty_cfrs.ndim == 3:
        empty_cfrs = (empty_cfrs,)
    bins = _delay_bins(0., ANCHOR_WINDOW_M)
    powers = np.zeros((len(RX_IDS), len(bins)))
    count = 0
    for h in empty_cfrs:
        response = _check_frame_response(h)
        for i, link in enumerate(response):
            profile = _fft_reference(link)[..., bins % DELAY_FFT_SIZE]
            powers[i] += np.mean(profile.real ** 2 + profile.imag ** 2, axis=0, dtype=float)
        count += 1
    if not count:
        raise ValueError("At least one empty-scene frame is required to anchor delay")
    peaks, valid = _refine_power_peak(powers, bins)
    if not np.all(valid & (abs(peaks) <= ANCHOR_WINDOW_M)):
        raise ValueError("An empty-scene link lacks an interior reference peak")
    return peaks


def normalize(cfr, f_hz, anchors):
    """Align within each link to a local reference peak and average usable symbols.

    The reference gain fraction is matched-tap power divided by the Hann-weighted
    mean CFR power. It indicates prominence on that link, independent of its absolute
    gain. Links without usable symbols have a complex NaN mean.
    """
    frequency = _check_frequencies(f_hz)
    h = _check_frame_response(cfr)
    anchors = np.asarray(anchors, dtype=float)
    if anchors.shape != (len(RX_IDS),) or not np.isfinite(anchors).all() or np.any(abs(anchors) > ANCHOR_WINDOW_M):
        raise ValueError("Expected one finite signed empty-scene anchor per receive link")

    shape = h.shape[:2]
    peaks = np.full(shape, np.nan)
    gains = np.full(shape, np.nan + 1j * np.nan)
    fractions = np.full(shape, np.nan)
    valid = np.zeros(shape, dtype=bool)
    mean = np.full((shape[0], len(frequency)), np.nan + 1j * np.nan)

    for i, (link, anchor) in enumerate(zip(h, anchors)):
        bins = _delay_bins(anchor, ALIGN_WINDOW_M)
        profile = _fft_reference(link)[..., bins % DELAY_FFT_SIZE]
        location, local = _refine_power_peak(profile.real ** 2 + profile.imag ** 2, bins)
        peaks[i, local] = location[local]
        deramped = link * np.exp(2j * np.pi * location[:, None] * frequency / speed_of_light)
        tap = deramped @ HANN
        total = (link.real ** 2 + link.imag ** 2) @ HANN
        fraction = np.divide(abs(tap) ** 2, total, out=np.zeros_like(total), where=total > 0.)
        inside = local & (abs(location - anchor) <= ALIGN_WINDOW_M) & (total > 0.)
        gains[i, inside], fractions[i, inside] = tap[inside], fraction[inside]
        valid[i] = inside & (fraction >= MIN_GAIN_FRACTION)
        if valid[i].any():
            mean[i] = (deramped[valid[i]] / tap[valid[i], None]).mean(axis=0)
    return AlignedCFR(mean, peaks, peaks - anchors[:, None], gains, fractions, valid)


def delay_power(h, f_hz, path_grid_m):
    """Evaluate rectangular-window delay power on a signed full-path grid in meters."""
    frequency = _check_frequencies(f_hz)
    response = np.asarray(h)
    grid = np.asarray(path_grid_m, dtype=float)
    if response.ndim < 1 or response.shape[-1] != len(frequency) or not np.iscomplexobj(response):
        raise ValueError("Expected complex responses with a last axis of 6,600 tones")
    if grid.ndim != 1 or not np.isfinite(grid).all():
        raise ValueError("Path grid must be a one-dimensional array of finite distances")
    if not len(grid):
        return np.empty((*response.shape[:-1], 0))
    power = np.empty((*response.shape[:-1], len(grid)))
    for start in range(0, len(grid), 128):
        stop = min(start + 128, len(grid))
        kernel = np.exp(2j * np.pi * frequency[:, None] * grid[start:stop] / speed_of_light)
        delay = (response @ kernel) / len(frequency)
        power[..., start:stop] = delay.real ** 2 + delay.imag ** 2
    return power

