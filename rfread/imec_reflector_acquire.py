"""Cache imec HDF5 indexing metadata and independent pose and clock datasets."""

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from threading import local
from time import sleep
from urllib.parse import quote

import h5py
import numpy as np
import requests


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = Path("D:/datasets/imec_reflector/round45")
MANIFEST = ROOT / "results/physical_cycles/45/acquisition.json"
WEBDAV = "https://cloud.ilabt.imec.be/public.php/dav/files/rGooqKzBTcbpkjG/mocap_reflector/"
REFERENCE_DATASETS = ("pose", "pose.timestamp", "radar.timestamp")
PARAMETER_DATASETS = ("ti.parameters", "pose.parameters", "radar.parameters", "qualisys.parameters")
EKF_DATASETS = ("ekf", "ekf.timestamp")
META_LIMIT = 3_000_000
REFERENCE_LIMIT = 350_000


@dataclass(frozen=True)
class Source:
    name: str
    bytes: int
    etag: str
    last_modified: str
    frames: int

    @property
    def url(self):
        return WEBDAV + quote(self.name, safe="")


SOURCES = {
    "jan": Source(
        "2022-01-06T13:13:13.102907.h5", 2_819_934_708, '"3107fe738ead615f8a1e67529a3bae10"',
        "Thu, 06 Jan 2022 12:45:36 GMT", 1445,
    ),
    "feb": Source(
        "2022-02-02T00:32:56.536454.h5", 2_621_732_921, '"6fe53024795b219790a4ebc23cbf95bf"',
        "Thu, 17 Feb 2022 07:42:09 GMT", 1355,
    ),
}


class Ranges(io.RawIOBase):
    """Read exact cached intervals and cap the bytes accepted from any source."""

    def __init__(self, source, offline):
        self.source = source
        self.offline = offline
        self.position = 0
        self.metadata = {}
        self.reference = {}
        self.starts = []
        self.metadata_bytes = 0
        self.thread = local()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {
            io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.source.bytes,
        }[whence] + offset
        if self.position < 0:
            raise ValueError("Negative HDF5 seek")
        return self.position

    def fetch(self, start, count):
        if self.offline:
            raise OSError(f"Uncached offline HDF5 range {start}+{count}")
        stop = start + count - 1
        expected = f"bytes {start}-{stop}/{self.source.bytes}"
        session = getattr(self.thread, "session", None)
        if session is None:
            session = self.thread.session = requests.Session()
        headers = {
            "Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity",
            "X-Requested-With": "XMLHttpRequest", "User-Agent": "imec-reflector-reference/1",
        }
        for attempt in range(3):
            try:
                with session.get(
                    self.source.url, params={"range": f"{start}-{stop}"}, headers=headers,
                    stream=True, timeout=(10, 25),
                ) as response:
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range") != expected
                        or response.headers.get("ETag") != self.source.etag
                        or response.headers.get("Content-Length") != str(count)
                    ):
                        raise OSError(
                            f"HDF5 range or source version mismatch for {start}+{count}: "
                            f"{response.status_code} {response.headers.get('Content-Range')}"
                        )
                    content = response.raw.read(count + 1)
                if len(content) != count:
                    raise OSError(f"Incomplete HDF5 range {start}+{count}")
                return content
            except (OSError, requests.RequestException):
                if attempt == 2:
                    raise
                sleep(0.5 * (attempt + 1))

    def read(self, count=-1):
        if count < 0:
            raise OSError("Whole-file download is outside the reference acquisition")
        count = max(0, min(count, self.source.bytes - self.position))
        if not count:
            return b""
        start = self.position
        self.position += count
        idx = bisect_right(self.starts, start) - 1
        if idx >= 0:
            ref_start = self.starts[idx]
            content = self.reference[ref_start]
            delta = start - ref_start
            if delta + count <= len(content):
                return content[delta:delta + count]
        key = start, count
        if key not in self.metadata:
            if self.metadata_bytes + count > META_LIMIT or count > 131_072:
                raise OSError(f"HDF5 indexing read exceeded metadata budget at {start}+{count}")
            self.metadata[key] = self.fetch(start, count)
            self.metadata_bytes += count
        return self.metadata[key]

    def readinto(self, buffer):
        content = self.read(len(buffer))
        buffer[:len(content)] = content
        return len(content)

    def prepare_reference(self, ranges, workers):
        self.starts = [start for start, _ in ranges]
        if self.offline:
            if [(start, len(content)) for start, content in sorted(self.reference.items())] != ranges:
                raise OSError("Cached intervals differ from the indexed HDF5 reference chunks")
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            work = [pool.submit(self.fetch, start, count) for start, count in ranges]
            for index, ((start, _), task) in enumerate(zip(ranges, work), start=1):
                self.reference[start] = task.result()
                if index % 500 == 0:
                    print(f"{self.source.name}: {index}/{len(ranges)} reference intervals", flush=True)


def layout(dataset):
    attrs = {}
    safe_attrs = {
        "adcStartTime", "azimuthBeforeElevation", "body", "framePeriod", "frequencySlope",
        "idleTime", "msg_type", "name", "numChirps", "numLoops", "numSamples",
        "rampEndTime", "samplingRate", "startFrequency", "topic", "txStartTime", "type",
    }
    for key in sorted(set(dataset.attrs) & safe_attrs):
        value = dataset.attrs[key]
        attrs[key] = value.item() if isinstance(value, np.generic) else value
    return {
        "shape": dataset.shape, "dtype": dataset.dtype.str, "chunks": dataset.chunks,
        "compression": dataset.compression, "attributes": attrs,
    }


def chunks(dataset):
    if not dataset.chunks or dataset.chunks[0] != 1 or dataset.chunks[1:] != dataset.shape[1:]:
        raise ValueError(f"Expected one full row per HDF5 chunk: {dataset.name}")
    if dataset.id.get_num_chunks() != dataset.shape[0]:
        raise ValueError(f"HDF5 chunk count differs from expected rows: {dataset.name}")
    table = np.empty((dataset.shape[0], 3), dtype=np.int64)
    for index in range(dataset.shape[0]):
        info = dataset.id.get_chunk_info(index)
        if (
            info.chunk_offset != (index,) + (0,) * (dataset.ndim - 1)
            or info.byte_offset is None
            or info.size <= 0
        ):
            raise ValueError(f"Unexpected HDF5 chunk coordinate for {dataset.name}[{index}]")
        table[index] = info.byte_offset, info.size, info.filter_mask
    return table


def reference_ranges(tables):
    intervals = []
    for start, count, _ in sorted(np.concatenate(tables).tolist()):
        if intervals and start < intervals[-1][0] + intervals[-1][1]:
            raise ValueError("HDF5 reference chunks overlap")
        if intervals and start == intervals[-1][0] + intervals[-1][1]:
            intervals[-1] = intervals[-1][0], intervals[-1][1] + count
        else:
            intervals.append((start, count))
    if sum(count for _, count in intervals) > REFERENCE_LIMIT:
        raise OSError("Indexed bodies exceed the reference-only transfer budget")
    return intervals


def check_outside_adc(intervals, adc_offsets, adc_sizes):
    order = np.argsort(adc_offsets)
    start = adc_offsets[order]
    end = start + adc_sizes[order]
    for offset, size in intervals:
        previous = np.searchsorted(start, offset, side="right") - 1
        if (previous >= 0 and end[previous] > offset) or (
            previous + 1 < len(start) and start[previous + 1] < offset + size
        ):
            raise ValueError(f"Reference or index request overlaps an ADC payload at {offset}+{size}")


def pack(blocks):
    sizes = np.array([len(content) for _, content in blocks], dtype=np.int64)
    offsets = np.array([start for start, _ in blocks], dtype=np.int64)
    content = np.frombuffer(b"".join(content for _, content in blocks), dtype=np.uint8)
    return offsets, sizes, content


def unpack(cache, key):
    starts, lengths, content = [cache[f"{key}_{name}"] for name in ("offsets", "lengths", "content")]
    chunks = bytes(content)
    position = 0
    for start, count in zip(starts.tolist(), lengths.tolist()):
        yield start, chunks[position:position + count]
        position += count
    if position != len(chunks):
        raise ValueError(f"Invalid cached HDF5 range length for {key}")


def write_npz(path, **arrays):
    temporary = path.with_name(path.name + ".part")
    with temporary.open("wb") as output:
        np.savez_compressed(output, **arrays)
    temporary.replace(path)


def evidence(path):
    content = path.read_bytes()
    return {"path": path.as_posix(), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def range_reader(source, range_path, offline):
    reader = Ranges(source, offline or range_path.is_file())
    if reader.offline:
        with np.load(range_path, allow_pickle=False) as saved:
            reader.metadata = {(start, len(content)): content for start, content in unpack(saved, "metadata")}
            reader.reference = dict(unpack(saved, "reference"))
            reader.metadata_bytes = sum(len(content) for content in reader.metadata.values())
    return reader


def save_range_cache(range_path, reader, ranges):
    if not range_path.is_file():
        meta = pack([(start, content) for (start, _), content in sorted(reader.metadata.items())])
        ref = pack(sorted(reader.reference.items()))
        write_npz(range_path, **{
            f"{key}_{name}": value
            for key, arrays in (("metadata", meta), ("reference", ref))
            for name, value in zip(("offsets", "lengths", "content"), arrays)
        })
    return {
        "index_or_attribute_count": len(reader.metadata), "index_or_attribute_bytes": reader.metadata_bytes,
        "selected_payload_range_count": len(ranges), "selected_payload_bytes": sum(count for _, count in ranges),
    }


def inspect(label, source, destination, offline, workers):
    path = destination / f"{label}_reference.npz"
    range_path = destination / f"{label}_ranges.npz"
    reader = range_reader(source, range_path, offline)
    fields = REFERENCE_DATASETS + PARAMETER_DATASETS + ("radar", "range_doppler", "range_azimuth", "camera", "depth")
    with h5py.File(reader, "r") as h5:
        schema = {key: layout(h5[key]) for key in fields}
        if (
            h5["radar"].shape != (source.frames, 128, 2, 4, 256, 2)
            or h5["pose"].shape != (source.frames, 7)
            or any(h5[key].shape != (source.frames, 1) for key in REFERENCE_DATASETS[1:])
        ):
            raise ValueError(f"Unexpected released layout: {source.name}")
        index = {key: chunks(h5[key]) for key in REFERENCE_DATASETS + ("radar",)}
        radar_offsets, radar_sizes, radar_masks = index["radar"].T
        ranges = reference_ranges([index[key] for key in REFERENCE_DATASETS])
        check_outside_adc(ranges, radar_offsets, radar_sizes)
        print(
            f"{source.name}: indexed {source.frames} frames and {len(ranges)} verified reference-only intervals",
            flush=True,
        )
        reader.prepare_reference(ranges, workers)
        pose, pose_time, radar_time = (h5[key][:] for key in REFERENCE_DATASETS)
    check_outside_adc(reader.metadata, radar_offsets, radar_sizes)
    interval_stats = save_range_cache(range_path, reader, ranges)
    write_npz(
        path, pose=pose, pose_timestamp_ms=pose_time[:, 0], radar_timestamp_ms=radar_time[:, 0],
        frame_index=np.arange(source.frames, dtype=np.int64), radar_adc_chunk_offset=radar_offsets,
        radar_adc_chunk_size=radar_sizes, radar_adc_chunk_filter_mask=radar_masks,
    )
    return {
        "source": {
            "name": source.name, "url": source.url, "bytes": source.bytes,
            "etag": source.etag, "last_modified": source.last_modified,
        },
        "schema": schema,
        "reference": evidence(path),
        "range_cache": evidence(range_path),
        "exact_intervals": interval_stats,
        "adc_index_only": {
            "frame_count": source.frames, "minimum_chunk_bytes": int(radar_sizes.min()),
            "maximum_chunk_bytes": int(radar_sizes.max()), "median_chunk_bytes": float(np.median(radar_sizes)),
            "body_bytes_acquired": 0,
        },
    }


def inspect_ekf(label, source, destination, offline, workers):
    path = destination / f"{label}_ekf.npz"
    range_path = destination / f"{label}_ekf_ranges.npz"
    with np.load(destination / f"{label}_reference.npz", allow_pickle=False) as primary:
        radar_offsets = primary["radar_adc_chunk_offset"]
        radar_sizes = primary["radar_adc_chunk_size"]
    reader = range_reader(source, range_path, offline)
    with h5py.File(reader, "r") as h5:
        schema = {key: layout(h5[key]) for key in EKF_DATASETS + ("ekf.parameters",)}
        if (
            h5["ekf"].shape != (source.frames, 24)
            or h5["ekf.timestamp"].shape != (source.frames, 1)
            or h5["ekf"].attrs["msg_type"] != "EstimatorStates"
        ):
            raise ValueError(f"Unexpected PX4 EKF state schema: {source.name}")
        ranges = reference_ranges([chunks(h5[key]) for key in EKF_DATASETS])
        check_outside_adc(ranges, radar_offsets, radar_sizes)
        print(f"{source.name}: {len(ranges)} verified EKF-only intervals", flush=True)
        reader.prepare_reference(ranges, workers)
        states = h5["ekf"][:]
        times = h5["ekf.timestamp"][:, 0]
    check_outside_adc(reader.metadata, radar_offsets, radar_sizes)
    interval_stats = save_range_cache(range_path, reader, ranges)
    write_npz(path, ekf_states=states, ekf_timestamp_ms=times)
    return {
        "scope": "Auxiliary PX4 EstimatorStates for attitude convention comparisons",
        "state_schema": "https://docs.px4.io/v1.13/en/msg_docs/estimator_states",
        "schema": schema,
        "reference": evidence(path),
        "range_cache": evidence(range_path),
        "exact_intervals": interval_stats,
    }


def acquire(destination, manifest, offline, workers, primary_only):
    destination.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        work = {
            label: pool.submit(inspect, label, source, destination, offline, workers)
            for label, source in SOURCES.items()
        }
        sources = {label: task.result() for label, task in work.items()}
        if not primary_only:
            work = {
                label: pool.submit(inspect_ekf, label, source, destination, offline, workers)
                for label, source in SOURCES.items()
            }
            for label, task in work.items():
                sources[label]["ekf"] = task.result()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_suffix(manifest.suffix + ".part")
    temporary.write_bytes((json.dumps({
        "paper": "https://arxiv.org/html/2301.02451",
        "dataset": "https://thesmartrobot.github.io/datasets",
        "scope": "Qualisys pose, native clocks, HDF5 indexes and attributes, and optional auxiliary PX4 states",
        "pose": "native unaltered 7-vector, position values are consistent with millimetres",
        "clocks": "separate native integer millisecond clocks; row indices do not establish simultaneity",
        "sources": sources,
    }, indent=2) + "\n").encode("utf-8"))
    temporary.replace(manifest)
    print(f"Verified and cached {sum(s.frames for s in SOURCES.values())} native reference rows", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination", type=Path, default=DESTINATION)
    cli.add_argument("--manifest", type=Path, default=MANIFEST)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--primary-only", action="store_true")
    cli.add_argument("--workers-per-source", type=int, default=8)
    args = cli.parse_args()
    acquire(args.destination.resolve(), args.manifest.resolve(), args.offline, args.workers_per_source, args.primary_only)


if __name__ == "__main__":
    main()
