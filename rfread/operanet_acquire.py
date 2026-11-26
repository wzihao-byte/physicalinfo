"""Inspect OPERAnet ZIP directories and retrieve selected experiments via HTTP ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import struct
import time
import zipfile
import zlib

import requests


COLLECTION = "https://api.figshare.com/v2/collections/5551209/versions/1"
ARTICLES = {"wificsi1": 16578428, "wificsi2": 16578431, "pwr": 16578203,
            "kinect": 16578191, "codes": 16578299, "uwb1": 16578245, "uwb2": 16578251}
DEFAULT_DATA = Path(r"D:\datasets\OPERAnet\selected")
BLOCK_BYTES = 4 * 1024 * 1024
EXPERIMENT = re.compile(r"exp[_-]?(\d{3})(?!\d)", re.IGNORECASE)


class FigshareZip(io.RawIOBase):
    def __init__(self, source):
        super().__init__()
        self.size = source["size"]
        self.original_url = self.url = source["download_url"]
        self.pos = 0
        self.session = requests.Session()

    def close(self):
        self.session.close()
        super().close()

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        starts = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}
        self.pos = starts[whence] + offset
        if self.pos < 0:
            raise OSError("Negative archive position.")
        return self.pos

    def range(self, start, stop):
        expected = f"bytes {start}-{stop - 1}/{self.size}"
        headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
        separator = "&" if "?" in self.original_url else "?"
        urls = (self.url, f"{self.original_url}{separator}range_retry={time.time_ns()}")
        for url in urls:
            response = self.session.get(url, headers=headers, stream=True, timeout=(12, 45))
            if response.status_code == 206 and response.headers.get("Content-Range") == expected:
                self.url = response.url
                return response
            actual = response.status_code, response.headers.get("Content-Range")
            response.close()
        raise OSError(f"Invalid archive byte range, expected {expected}, received {actual}.")

    def read(self, size=-1):
        length = self.size - self.pos if size < 0 else min(size, self.size - self.pos)
        if length <= 0:
            return b""
        with self.range(self.pos, self.pos + length) as response:
            data = response.content
        if len(data) != length:
            raise OSError("Truncated archive range.")
        self.pos += length
        return data


def source_info(modality):
    article = f"https://api.figshare.com/v2/articles/{ARTICLES[modality]}/versions/1"
    response = requests.get(article, timeout=(12, 25))
    response.raise_for_status()
    [source] = response.json()["files"]
    return {"article": article, "id": source["id"], "name": source["name"], "size": source["size"],
            "md5": source["computed_md5"], "download_url": source["download_url"]}


def write_member(remote, member, path):
    if path.is_file() and path.stat().st_size == member.file_size:
        checksum, crc = hashlib.sha256(), 0
        with path.open("rb") as existing:
            for block in iter(lambda: existing.read(BLOCK_BYTES), b""):
                checksum.update(block)
                crc = zlib.crc32(block, crc)
        if crc == member.CRC:
            return checksum.hexdigest()
    remote.seek(member.header_offset)
    header = remote.read(30)
    if header[:4] != b"PK\x03\x04" or member.flag_bits & 1:
        raise ValueError(f"Cannot extract {member.filename!r}.")
    name_length, extra_length = struct.unpack_from("<HH", header, 26)
    start = member.header_offset + 30 + name_length + extra_length
    method = member.compress_type
    if method not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"Unsupported ZIP method {method} for {member.filename!r}.")
    decoder = zlib.decompressobj(-zlib.MAX_WBITS) if method == zipfile.ZIP_DEFLATED else None
    out_hash, crc, written = hashlib.sha256(), 0, 0
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    try:
        with temp.open("wb") as out, remote.range(start, start + member.compress_size) as response:
            for block in response.iter_content(BLOCK_BYTES):
                decoded = decoder.decompress(block) if decoder is not None else block
                out.write(decoded)
                written += len(decoded)
                crc = zlib.crc32(decoded, crc)
                out_hash.update(decoded)
        if written != member.file_size or crc != member.CRC or (decoder is not None and not decoder.eof):
            raise OSError(f"Size or CRC32 mismatch extracting {member.filename!r}.")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return out_hash.hexdigest()


def read_codes(source, destination):
    response = requests.get(source["download_url"], timeout=(12, 45))
    response.raise_for_status()
    contents = response.content
    if len(contents) != source["size"] or hashlib.md5(contents).hexdigest() != source["md5"]:
        raise OSError("Official code archive size or MD5 mismatch.")
    files = []
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        for member in archive.infolist():
            basename = PurePosixPath(member.filename).name
            if member.is_dir() or member.filename.startswith("__MACOSX/") or basename.startswith("."):
                continue
            entry = {"member": member.filename, "experiment": None, "compressed_bytes": member.compress_size,
                     "bytes": member.file_size, "crc32": f"{member.CRC:08x}"}
            if destination is not None:
                path = destination / "codes" / basename
                path.parent.mkdir(parents=True, exist_ok=True)
                data = archive.read(member)
                path.write_bytes(data)
                entry.update({"path": str(path), "sha256": hashlib.sha256(data).hexdigest()})
            files.append(entry)
    return {"source": source, "members": files}


def read_modality(modality, experiments, destination):
    source = source_info(modality)
    if modality == "codes":
        return read_codes(source, destination)
    files = []
    with FigshareZip(source) as remote, zipfile.ZipFile(remote) as archive:
        for member in archive.infolist():
            basename = PurePosixPath(member.filename).name
            if member.is_dir() or member.filename.startswith("__MACOSX/") or basename.startswith("."):
                continue
            number = EXPERIMENT.search(basename)
            number = int(number[1]) if number else None
            if experiments and number not in experiments:
                continue
            entry = {"member": member.filename, "experiment": number, "compressed_bytes": member.compress_size,
                     "bytes": member.file_size, "crc32": f"{member.CRC:08x}"}
            if destination is not None:
                path = destination / modality / basename
                entry.update({"path": str(path), "sha256": write_member(remote, member, path)})
            files.append(entry)
    absent = sorted(set(experiments or ()) - {entry["experiment"] for entry in files})
    return {"source": source, "members": files, "missing_experiments": absent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modalities", nargs="+", choices=ARTICLES, default=["wificsi1", "wificsi2", "pwr", "kinect"])
    parser.add_argument("--experiments", nargs="+", type=int)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--destination", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.download and not args.experiments:
        parser.error("--download requires explicit --experiments.")
    destination = args.destination.resolve() if args.download else None
    with ThreadPoolExecutor(max_workers=len(args.modalities)) as pool:
        futures = {modality: pool.submit(read_modality, modality, args.experiments, destination)
                   for modality in args.modalities}
        archives = {modality: future.result() for modality, future in futures.items()}
    payload = {"collection": COLLECTION, "experiments_requested": args.experiments, "archives": archives}
    result = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(result, encoding="utf-8")
    else:
        print(result)


if __name__ == "__main__":
    main()
