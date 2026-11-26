"""Pin Rhino's independent position files and HDF5 RF axes without reading IQ."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO, RawIOBase
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import requests


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "output" / "rhino_cache"
MANIFEST = ROOT / "results" / "physical_cycles" / "47" / "acquisition.json"
DOI = "10.71758/refodat.72"
BASE_URL = (
    "https://refodat.de/api/v2/objects/refodat_mods_00000072/"
    "derivates/refodat_derivate_00000004/contents/"
)
CHANNEL_DIR = "rhino/Tx_0_to_Rx_0-350/Data/"
RF_URL = BASE_URL + CHANNEL_DIR + "FrequencyResponses.h5"
RF_MD5 = "7512fcaccf88d9dc98fff2b98e36fa1c"
RF_BYTES = 4_600_901_448
RF_SHAPE = (15_600, 1_024, 36)
RF_DTYPE = np.dtype([("real", "<f4"), ("imag", "<f4")])
IQ_START = 8_192
IQ_END = IQ_START + int(np.prod(RF_SHAPE)) * RF_DTYPE.itemsize
REFERENCE = {
    "tx": (CHANNEL_DIR + "LocationTx.h5", 16_200, "0c8fe07e3b671546d3167f8c6e7b2e1e"),
    "rx": (CHANNEL_DIR + "LocationRx.h5", 16_200, "c6754a9f5e973dee50455b0ff36efac0"),
    "sphere_1": ("rhino/Sphere_1/Data/Location.h5", 640_384, "66a1e26429153db44fc47b28deb6811c"),
    "sphere_2": ("rhino/Sphere_2/Data/Location.h5", 640_384, "d0aaa2fceae6ff69bbb39ab4b4862ddf"),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(data)
    temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def npz_bytes(**arrays):
    stream = BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


def request_exact(url, status, size, headers=None):
    with requests.get(url, headers=headers, timeout=(15, 60), stream=True) as response:
        if response.status_code != status:
            raise RuntimeError(f"Expected HTTP {status}, got {response.status_code} for {url}")
        content = response.raw.read(size + 1)
        if len(content) != size:
            raise ValueError(f"Expected {size} bytes from {url}, got {len(content)}")
        return content, response.headers


def file_receipt(path, content):
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "bytes": len(content),
        "sha256": sha256(content),
    }


def acquire_reference(label, offline):
    remote, size, expected_md5 = REFERENCE[label]
    url = BASE_URL + remote
    local = DESTINATION / f"{label}.h5"
    if local.exists():
        content = local.read_bytes()
    elif offline:
        raise FileNotFoundError(local)
    else:
        content, _ = request_exact(url, 200, size)

    if len(content) != size or hashlib.md5(content).hexdigest() != expected_md5:
        raise ValueError(f"Published size or MD5 mismatch for {label}: {url}")
    if not local.exists():
        atomic_write(local, content)
    return {**file_receipt(local, content), "url": url, "archive_md5": expected_md5}


def acquire_metadata_range(first, stop):
    if not ((0 <= first < stop <= IQ_START) or (IQ_END <= first < stop <= RF_BYTES)):
        raise ValueError(f"Requested metadata [{first},{stop}) intersects IQ")
    length = stop - first
    last = stop - 1
    tag = f'"{RF_MD5}"'
    content, headers = request_exact(
        RF_URL, 206, length, {"Range": f"bytes={first}-{last}", "If-Match": tag}
    )
    if headers.get("Content-Range") != f"bytes {first}-{last}/{RF_BYTES}" or headers.get("ETag") != tag:
        raise ValueError("RF archive returned a mismatched Content-Range or validator")
    return content


class MetadataFile(RawIOBase):
    """Expose the verified HDF metadata segments, locally zeroing the entire IQ extent."""

    def __init__(self, prefix, suffix):
        if len(prefix) != IQ_START or len(suffix) != RF_BYTES - IQ_END:
            raise ValueError("Unexpected Rhino metadata extent length")
        self.segments = ((0, prefix), (IQ_END, suffix))
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, RF_BYTES)[whence] + offset
        return self.position

    def readinto(self, target):
        count = min(len(target), RF_BYTES - self.position)
        if count <= 0:
            return 0
        target[:count] = bytes(count)
        end = self.position + count
        for segment_start, segment in self.segments:
            start = max(self.position, segment_start)
            stop = min(end, segment_start + len(segment))
            if stop > start:
                target[start - self.position : stop - self.position] = segment[
                    start - segment_start : stop - segment_start
                ]
        self.position = end
        return count


def scalar_attr(dataset, key, default=None):
    return np.asarray(dataset.attrs.get(key, default)).item()


def scaled_axis(dataset):
    scale = float(scalar_attr(dataset, "UnitScaler"))
    return dataset[:].astype(np.float64) * scale, scale


def array_span(array):
    step = np.diff(array)
    median = float(np.median(step))
    return {
        "first": float(array[0]),
        "last": float(array[-1]),
        "median_step": median,
        "max_abs_step_deviation": float(np.max(np.abs(step - median))),
    }


def read_rf_axes(prefix, suffix):
    with h5py.File(MetadataFile(prefix, suffix), "r") as file:
        rf = file["/FrequencyResponses/Data"]
        if (
            rf.shape != RF_SHAPE or rf.dtype != RF_DTYPE or rf.chunks is not None
            or rf.id.get_offset() != IQ_START or rf.id.get_storage_size() != IQ_END - IQ_START
        ):
            raise ValueError("Rhino IQ extent differs from the pinned layout")

        meta = file["/FrequencyResponses/MetaData"]
        time_s, time_scale = scaled_axis(meta["Snapshot/TimeStamp"])
        frequency_hz, frequency_scale = scaled_axis(meta["Frequency/Frequency"])
        angle_deg, angle_scale = scaled_axis(meta["Angle/BistaticAngle"])
        snapshot_index = meta["Snapshot/Index"][:]
    if (
        (len(time_s), len(frequency_hz), len(angle_deg)) != RF_SHAPE
        or not np.all(np.diff(time_s) > 0)
        or not np.all(np.diff(frequency_hz) > 0)
        or not np.array_equal(angle_deg, np.arange(0, 360, 10))
        or not np.array_equal(snapshot_index, np.arange(snapshot_index[0], snapshot_index[0] + len(time_s)))
    ):
        raise ValueError("Unexpected native clock, frequency, angle, or index sequence")
    arrays = {
        "time_s": time_s,
        "frequency_hz": frequency_hz,
        "angle_deg": angle_deg,
        "snapshot_index": snapshot_index,
    }
    description = {
        "unit_scalers": {"time": time_scale, "frequency": frequency_scale, "angle": angle_scale},
        "time_seconds": array_span(time_s),
        "frequency_hz": array_span(frequency_hz),
        "center_frequency_hz": float(frequency_hz[len(frequency_hz) // 2]),
        "angle_deg": angle_deg.tolist(),
        "snapshot_index_bounds_inclusive": [int(snapshot_index[0]), int(snapshot_index[-1])],
    }
    return arrays, description


def reference_summary(label, path, axes):
    with h5py.File(path, "r") as file:
        pose = file["PoseData"]
        positions = [pose[f"Pos{dim}"] for dim in "XYZ"]
        scales = [float(scalar_attr(axis, "UnitScaler", 1.0)) for axis in positions]
        coords = np.column_stack([axis[:].astype(np.float64) * scale for axis, scale in zip(positions, scales)])
        expected_rows = {"tx": 1, "rx": RF_SHAPE[2]}.get(label, RF_SHAPE[0])
        if coords.shape != (expected_rows, 3) or not np.isfinite(coords).all():
            raise ValueError(f"Invalid pose axes for {label}")
        result = {
            "rows": expected_rows,
            "position_unit_scalers": scales,
            "position_scaler_present": ["UnitScaler" in axis.attrs for axis in positions],
            "position_min": coords.min(axis=0).tolist(),
            "position_max": coords.max(axis=0).tolist(),
        }
        if label.startswith("sphere"):
            index = pose["MetaData/Snapshot/Index"][:]
            time, scale = scaled_axis(pose["MetaData/Snapshot/TimeStamp"])
            if index.shape != axes["snapshot_index"].shape or time.shape != axes["time_s"].shape:
                raise ValueError(f"Unexpected reference clock length for {label}")
            if not np.isfinite(time).all():
                raise ValueError(f"Non-finite clock for {label}")
            result |= {
                "snapshot_indices_equal_rf": bool(np.array_equal(index, axes["snapshot_index"])),
                "snapshot_times_equal_rf": bool(np.array_equal(time, axes["time_s"])),
                "max_abs_index_aligned_clock_difference_s": float(np.max(np.abs(time - axes["time_s"]))),
                "time_unit_scaler": scale,
                "time_seconds": array_span(time),
            }
        else:
            angle, scale = scaled_axis(pose["MetaData/Angle/BistaticAngle"])
            result |= {
                "angle_unit_scaler": scale,
                "angle_deg": angle.tolist(),
                "angles_equal_rf": bool(np.array_equal(angle, axes["angle_deg"])),
            }
        return result


def acquire(offline=False):
    metadata_path = DESTINATION / "rf_hdf_metadata.npz"
    axes_path = DESTINATION / "rf_axes.npz"
    with ThreadPoolExecutor(max_workers=6) as pool:
        references = {
            label: pool.submit(acquire_reference, label, offline)
            for label in REFERENCE
        }
        if offline:
            previous = json.loads(MANIFEST.read_text(encoding="utf-8"))
            archived_metadata = metadata_path.read_bytes()
            if file_receipt(metadata_path, archived_metadata) != previous["rf_metadata_cache"]:
                raise ValueError("Cached RF metadata does not match the acquisition receipt")
            with np.load(BytesIO(archived_metadata), allow_pickle=False) as cached:
                prefix = cached["prefix"].tobytes()
                suffix = cached["suffix"].tobytes()
        else:
            opening = pool.submit(acquire_metadata_range, 0, IQ_START)
            closing = pool.submit(acquire_metadata_range, IQ_END, RF_BYTES)
            prefix, suffix = opening.result(), closing.result()
            archived_metadata = npz_bytes(
                prefix=np.frombuffer(prefix, dtype=np.uint8),
                suffix=np.frombuffer(suffix, dtype=np.uint8),
            )
        receipts = {label: job.result() for label, job in references.items()}

    axes, description = read_rf_axes(prefix, suffix)
    for label, receipt in receipts.items():
        receipt["qa"] = reference_summary(label, ROOT / receipt["path"], axes)
    axes_content = npz_bytes(**axes)
    receipt = {
        "doi": DOI,
        "sources": receipts,
        "rf_archive": {
            "url": RF_URL,
            "file_bytes": RF_BYTES,
            "archive_md5": RF_MD5,
            "shape": list(RF_SHAPE),
            "dtype": [list(field) for field in RF_DTYPE.descr],
            "storage": "unfiltered, contiguous, C order",
            "iq_start_inclusive": IQ_START,
            "iq_end_exclusive": IQ_END,
            "metadata_only": True,
            "metadata_ranges": [
                {"first_byte": 0, "stop_exclusive": IQ_START, "sha256": sha256(prefix)},
                {"first_byte": IQ_END, "stop_exclusive": RF_BYTES, "sha256": sha256(suffix)},
            ],
        },
        "rf_metadata_cache": file_receipt(metadata_path, archived_metadata),
        "rf_axes": file_receipt(axes_path, axes_content) | description,
    }
    receipt_bytes = (json.dumps(receipt, indent=2, allow_nan=False, sort_keys=True) + "\n").encode("utf-8")
    if offline:
        if MANIFEST.read_bytes() != receipt_bytes or axes_path.read_bytes() != axes_content:
            raise ValueError("Cached references or axes differ from the acquisition receipt")
    else:
        atomic_write(metadata_path, archived_metadata)
        atomic_write(axes_path, axes_content)
        atomic_write(MANIFEST, receipt_bytes)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Verify the cached acquisition without network calls.")
    args = parser.parse_args()
    acquire(offline=args.offline)
    print(MANIFEST)


if __name__ == "__main__":
    main()

