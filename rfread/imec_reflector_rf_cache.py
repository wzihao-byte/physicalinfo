"""Cache only the frozen imec reflector raw ADC frames."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .imec_reflector_acquire import (
    DESTINATION, MANIFEST as REFERENCE_MANIFEST, Ranges, SOURCES, chunks, range_reader,
)


RF_MANIFEST = REFERENCE_MANIFEST.with_name("rf_acquisition.json")
FRAME_SHAPE = (128, 2, 4, 256, 2)
ADC_DTYPE = np.dtype("<i2")
FRAME_BYTES = int(np.prod(FRAME_SHAPE)) * ADC_DTYPE.itemsize
LZF_FILTER_ID = 32000


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _file_fingerprint(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def _verify_file(entry):
    path = Path(entry["path"])
    actual = _file_fingerprint(path)
    if any(actual[key] != entry[key] for key in ("bytes", "sha256")):
        raise ValueError(f"Fingerprint differs from the pinned file: {path}")
    return path


def _normalize_selection(selected_frames):
    if not isinstance(selected_frames, dict) or not selected_frames or not selected_frames.keys() <= SOURCES.keys():
        raise ValueError("Expected a nonempty selection mapping known imec source labels to frame indices")
    selection = {}
    for label in sorted(selected_frames):
        indices = selected_frames[label]
        if not isinstance(indices, (list, tuple)) or not indices:
            raise ValueError(f"Expected a nonempty list of frame indices for {label}")
        if any(type(index) is not int or not 0 <= index < SOURCES[label].frames for index in indices):
            raise ValueError(f"Invalid ADC frame index in {label}")
        if len(set(indices)) != len(indices):
            raise ValueError(f"Repeated ADC frame index in {label}")
        selection[label] = sorted(indices)
    return selection


def _validate_layout(dataset, num_frames):
    if (
        dataset.shape != (num_frames, *FRAME_SHAPE)
        or dataset.dtype.str != ADC_DTYPE.str
        or dataset.chunks != (1, *FRAME_SHAPE)
    ):
        raise ValueError("Unexpected native imec ADC type, dimensions, or chunk dimensions")
    pipeline = dataset.id.get_create_plist()
    if pipeline.get_nfilters() != 1:
        raise ValueError("Expected one native imec ADC filter")
    filter_id, _, parameters, name = pipeline.get_filter(0)
    if filter_id != LZF_FILTER_ID or name != b"lzf" or not parameters or parameters[-1] != FRAME_BYTES:
        raise ValueError("Unexpected native imec ADC LZF filter parameters")


def _frame_index(source, item):
    reference_path = _verify_file(item["reference"])
    metadata_path = _verify_file(item["range_cache"])
    with np.load(reference_path, allow_pickle=False) as reference:
        frame_index = reference["frame_index"]
        index = np.column_stack([
            reference["radar_adc_chunk_offset"],
            reference["radar_adc_chunk_size"],
            reference["radar_adc_chunk_filter_mask"],
        ])
    if index.shape != (source.frames, 3) or index.dtype.kind != "i" or not np.array_equal(
        frame_index, np.arange(source.frames, dtype=np.int64)
    ):
        raise ValueError(f"Invalid frozen chunk table for {source.name}")
    with range_reader(source, metadata_path, offline=True) as reader:
        with h5py.File(reader, "r") as h5:
            _validate_layout(h5["radar"], source.frames)
            indexed = chunks(h5["radar"])
    if not np.array_equal(index, indexed):
        raise ValueError(f"Frozen ADC chunk table differs from HDF5 metadata for {source.name}")
    starts, sizes, masks = index.T
    order = np.argsort(starts)
    if (
        (starts <= 0).any() or (sizes <= 0).any() or (starts + sizes > source.bytes).any()
        or np.any(starts[order][1:] < (starts + sizes)[order][:-1])
        or not np.isin(masks, (0, 1)).all()
        or np.any((masks == 0) & (sizes >= FRAME_BYTES))
        or np.any((masks == 1) & (sizes != FRAME_BYTES))
    ):
        raise ValueError(f"Invalid ADC chunk extent or filter mask for {source.name}")
    return index


def _decode_chunk(decoder, content, mask):
    if mask == 1:
        if len(content) != FRAME_BYTES:
            raise ValueError("Unfiltered imec ADC chunk has the wrong byte count")
        return np.frombuffer(content, dtype=ADC_DTYPE).reshape(FRAME_SHAPE)
    if mask != 0 or not 0 < len(content) < FRAME_BYTES:
        raise ValueError("Malformed imec ADC LZF chunk or unsupported filter mask")
    decoder.id.write_direct_chunk((0,) * decoder.ndim, content, filter_mask=mask)
    return decoder[0]


def _chunk_manifest(indices, table):
    return [
        dict(frame_index=frame, byte_offset=int(start), stored_bytes=int(size), filter_mask=int(mask))
        for frame, (start, size, mask) in zip(indices, table[indices])
    ]


def _cache_source(source, expected_chunks, destination, workers):
    frames = np.array([entry["frame_index"] for entry in expected_chunks], dtype=np.int64)
    adc = np.empty((len(frames), *FRAME_SHAPE), dtype=ADC_DTYPE)
    intervals = [(entry["byte_offset"], entry["stored_bytes"]) for entry in expected_chunks]
    observations = []
    # Decode through a one-chunk memory-only HDF5 file. Disabling the raw-chunk
    # cache permits repeated writes to the same coordinate without a stale read.
    with Ranges(source, offline=False) as remote:
        with h5py.File(BytesIO(), "w", rdcc_nbytes=0, rdcc_nslots=0) as h5:
            decoder = h5.create_dataset(
                "frame", shape=(1, *FRAME_SHAPE), chunks=(1, *FRAME_SHAPE),
                dtype=ADC_DTYPE, compression="lzf",
            )
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = [pool.submit(remote.fetch, start, count) for start, count in intervals]
                for i, (descriptor, result) in enumerate(zip(expected_chunks, pending)):
                    content = result.result()
                    if len(content) != descriptor["stored_bytes"]:
                        raise ValueError("Downloaded ADC chunk differs from the selected byte extent")
                    adc[i] = _decode_chunk(decoder, content, descriptor["filter_mask"])
                    observations.append({
                        **descriptor,
                        "stored_sha256": _sha256(content),
                        "decoded_sha256": _sha256(adc[i]),
                    })
    with destination.open("wb") as handle:
        np.savez(handle, adc=adc, frame_index=frames)
    return observations


def _validate_cached(previous, expected):
    if previous.keys() != expected.keys() or {
        key: val for key, val in previous.items() if key != "sources"
    } != {key: val for key, val in expected.items() if key != "sources"}:
        raise ValueError("Existing imec ADC cache was created with different frozen inputs")
    if previous["sources"].keys() != expected["sources"].keys():
        raise ValueError("Existing imec ADC cache has different source labels")
    for label, source in expected["sources"].items():
        saved = previous["sources"][label]
        if any(saved[key] != source[key] for key in ("source", "reference_index_sha256", "frame_indices")):
            raise ValueError(f"Existing {label} ADC cache has a different source or selection")
        indexed = source["chunks"]
        recorded = saved["chunks"]
        if len(indexed) != len(recorded) or any(
            any(row[key] != value for key, value in item.items()) for item, row in zip(indexed, recorded)
        ):
            raise ValueError(f"Existing {label} ADC cache has a different chunk plan")
        if saved["cache"]["path"] != source["cache"]["path"]:
            raise ValueError(f"Existing {label} ADC cache is pinned to a different destination")
        with np.load(_verify_file(saved["cache"]), allow_pickle=False) as cache:
            frames = cache["frame_index"]
            adc = cache["adc"]
            if (
                set(cache.files) != {"adc", "frame_index"}
                or frames.dtype != np.dtype("int64")
                or frames.tolist() != source["frame_indices"]
                or adc.dtype.str != ADC_DTYPE.str
                or adc.shape != (len(frames), *FRAME_SHAPE)
            ):
                raise ValueError(f"Existing {label} ADC cache has an unexpected layout")
            for payload, descriptor in zip(adc, recorded):
                if _sha256(payload) != descriptor["decoded_sha256"]:
                    raise ValueError(f"Existing {label} decoded ADC fingerprint differs")
    return previous


def cache_frames(
    selected_frames, acquisition_path=REFERENCE_MANIFEST, destination=DESTINATION,
    manifest=RF_MANIFEST, offline=False, workers=8, selection_sha256=None,
):
    """Fetch and decode only the indexed chunks identified by selected_frames."""
    selected = _normalize_selection(selected_frames)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    acquisition_path = Path(acquisition_path)
    destination = Path(destination).resolve()
    manifest = Path(manifest).resolve()
    acquisition_bytes = acquisition_path.read_bytes()
    acquisition = json.loads(acquisition_bytes)
    selection_bytes = (json.dumps(selected, separators=(",", ":"), sort_keys=True) + "\n").encode()
    expected = {
        "reference_acquisition_sha256": _sha256(acquisition_bytes),
        "selection_sha256": selection_sha256,
        "selected_frames_sha256": _sha256(selection_bytes),
        "adc_dtype": ADC_DTYPE.str,
        "adc_frame_shape": list(FRAME_SHAPE),
        "sources": {},
    }
    for label, frame_indices in selected.items():
        source = SOURCES[label]
        item = acquisition["sources"][label]
        identity = {
            "name": source.name, "url": source.url, "bytes": source.bytes,
            "etag": source.etag, "last_modified": source.last_modified,
        }
        if identity != item["source"]:
            raise ValueError(f"Unexpected imec source identity for {label}")
        table = _frame_index(source, item)
        expected["sources"][label] = {
            "source": identity,
            "reference_index_sha256": item["reference"]["sha256"],
            "frame_indices": frame_indices,
            "chunks": _chunk_manifest(frame_indices, table),
            "cache": {"path": (destination / f"{label}_adc.npz").as_posix()},
        }

    if manifest.is_file():
        return _validate_cached(json.loads(manifest.read_bytes()), expected)
    if offline:
        raise FileNotFoundError(f"No verified offline ADC cache manifest: {manifest}")

    destination.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".imec-adc-", dir=destination) as directory:
        staging = Path(directory)
        for label, item in expected["sources"].items():
            path = staging / Path(item["cache"]["path"]).name
            print(f"Fetching {len(item['chunks'])} frozen {label} ADC chunks", flush=True)
            item["chunks"] = _cache_source(SOURCES[label], item["chunks"], path, workers)
            item["cache"].update(_file_fingerprint(path))
        for item in expected["sources"].values():
            path = Path(item["cache"]["path"])
            (staging / path.name).replace(path)
    with TemporaryDirectory(prefix=".imec-adc-manifest-", dir=manifest.parent) as directory:
        temporary = Path(directory) / manifest.name
        temporary.write_text(json.dumps(expected, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(manifest)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True, help="Frozen JSON with a selected_frames mapping")
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--acquisition", type=Path, default=REFERENCE_MANIFEST)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--manifest", type=Path, default=RF_MANIFEST)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    selection_bytes = args.selection.read_bytes()
    if _sha256(selection_bytes) != args.selection_sha256.lower():
        raise ValueError("Frozen frame selection SHA-256 does not match")
    selection = json.loads(selection_bytes)
    cache_frames(
        selection.get("selected_frames", selection), args.acquisition, args.destination,
        args.manifest, args.offline, args.workers, args.selection_sha256.lower(),
    )


if __name__ == "__main__":
    main()
