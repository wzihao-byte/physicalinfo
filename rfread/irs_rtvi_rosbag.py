"""Decode the selected ROS 1 bag v2 connections in the IRS RTVI release."""

import bz2
from collections import Counter
from io import BytesIO
import struct

import numpy as np


MAGIC = b"#ROSBAG V2.0\n"
ROS_TYPES = {
    "sensor_msgs/PointCloud2": "1158d486dd51d683ce2f1be655c3c181",
    "std_msgs/Header": "2176decaecbce78abc3b96ef049fabed",
}
POINT_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def exact(stream, size):
    result = stream.read(size)
    if len(result) != size:
        raise ValueError(f"Truncated ROS bag data at byte {stream.tell() - len(result)}.")
    return result


def unpack(stream, layout):
    return struct.unpack(layout, exact(stream, struct.calcsize(layout)))


def counted(stream):
    size, = unpack(stream, "<I")
    return exact(stream, size)


def fields(payload):
    stream = BytesIO(payload)
    result = {}
    while stream.tell() < len(payload):
        key, separator, value = counted(stream).partition(b"=")
        if not separator or key in result:
            raise ValueError("Invalid ROS bag record fields.")
        result[key] = value
    return result


def record(stream):
    return fields(counted(stream)), counted(stream)


def integer(header, key, layout="<I"):
    return struct.unpack(layout, header[key])[0]


def timestamp_ns(seconds, nanos):
    if nanos >= 1_000_000_000:
        raise ValueError("Invalid ROS timestamp nanoseconds.")
    return seconds * 1_000_000_000 + nanos


def message_header(stream):
    seq, seconds, nanos = unpack(stream, "<III")
    frame_id = counted(stream).decode("utf-8")
    return seq, timestamp_ns(seconds, nanos), frame_id


def trigger(payload):
    stream = BytesIO(payload)
    header = message_header(stream)
    if stream.tell() != len(payload):
        raise ValueError("Unexpected bytes after the radar trigger Header.")
    return header


def point_cloud(payload):
    stream = BytesIO(payload)
    header = message_header(stream)
    height, width, field_count = unpack(stream, "<III")
    point_fields = []
    for _ in range(field_count):
        name = counted(stream).decode("utf-8")
        offset, type_id, count = unpack(stream, "<IBI")
        point_fields.append({"name": name, "offset": offset, "datatype": type_id, "count": count})
    big_endian, point_step, row_step = unpack(stream, "<?II")
    points = counted(stream)
    dense, = unpack(stream, "<?")
    if stream.tell() != len(payload) or len(points) != height * row_step or row_step < width * point_step:
        raise ValueError("Invalid PointCloud2 data length or stride.")

    prefix = ">" if big_endian else "<"
    dtype = np.dtype({
        "names": [item["name"] for item in point_fields],
        "offsets": [item["offset"] for item in point_fields],
        "formats": [
            np.dtype(prefix + POINT_TYPES[item["datatype"]])
            if item["count"] == 1
            else (np.dtype(prefix + POINT_TYPES[item["datatype"]]), (item["count"],))
            for item in point_fields
        ],
        "itemsize": point_step,
    })
    values = np.ndarray((height, width), dtype=dtype, buffer=points, strides=(row_step, point_step))
    layout = {"point_step": point_step, "is_bigendian": big_endian, "fields": point_fields}
    return header, layout, (height, width, row_step, dense), values


def bag_index(stream, selected_topics):
    if exact(stream, len(MAGIC)) != MAGIC:
        raise ValueError("Expected a ROS 1 bag v2 file.")
    header, _ = record(stream)
    if header[b"op"] != b"\x03":
        raise ValueError("Missing ROS bag header.")
    index = integer(header, b"index_pos", "<Q")
    if index <= stream.tell():
        raise ValueError("Missing ROS bag index.")
    stream.seek(index)
    connections = {}
    for _ in range(integer(header, b"conn_count")):
        conn, payload = record(stream)
        details = fields(payload)
        if conn[b"op"] != b"\x07":
            raise ValueError("Missing ROS bag connection.")
        number = integer(conn, b"conn")
        topic = conn[b"topic"].decode("utf-8")
        msg_type = details[b"type"].decode("utf-8")
        checksum = details[b"md5sum"].decode("ascii")
        if topic in selected_topics and (msg_type != selected_topics[topic] or checksum != ROS_TYPES[msg_type]):
            raise ValueError(f"Unrecognized message definition for {topic}.")
        if number in connections:
            raise ValueError(f"Duplicate ROS bag connection ID {number}.")
        connections[number] = {"connection_id": number, "topic": topic, "type": msg_type, "md5sum": checksum,
                               "callerid": details.get(b"callerid", b"").decode("utf-8")}
    if not set(selected_topics) <= {row["topic"] for row in connections.values()}:
        raise ValueError("The ROS bag is missing selected topics.")

    chunks = []
    totals = Counter()
    for _ in range(integer(header, b"chunk_count")):
        chunk, payload = record(stream)
        count = integer(chunk, b"count")
        offset = integer(chunk, b"chunk_pos", "<Q")
        if (chunk[b"op"] != b"\x06" or integer(chunk, b"ver") != 1 or len(payload) != count * 8
                or not len(MAGIC) <= offset < index):
            raise ValueError("Invalid ROS bag chunk index.")
        counts = dict(struct.iter_unpack("<II", payload))
        if len(counts) != count or not set(counts) <= connections.keys():
            raise ValueError("Invalid connection IDs in the ROS bag chunk index.")
        totals.update(counts)
        selected_counts = {key: count for key, count in counts.items() if connections[key]["topic"] in selected_topics}
        if selected_counts:
            chunks.append((offset, selected_counts))
    if stream.read(1):
        raise ValueError("Unexpected trailing ROS bag data.")
    return connections, chunks, totals


def selected_messages(stream, chunks, compression_counts):
    for offset, expected in chunks:
        stream.seek(offset)
        header, payload = record(stream)
        if header[b"op"] != b"\x05":
            raise ValueError("Expected ROS bag chunk.")
        compression = header[b"compression"].decode("ascii")
        if compression == "bz2":
            payload = bz2.decompress(payload)
        elif compression == "lz4":
            import lz4.frame

            payload = lz4.frame.decompress(payload)
        elif compression != "none":
            raise ValueError(f"Unsupported ROS bag chunk compression: {compression}.")
        if len(payload) != integer(header, b"size"):
            raise ValueError("ROS bag chunk size mismatch.")
        chunk = BytesIO(payload)
        counts = Counter()
        while chunk.tell() < len(payload):
            message = fields(counted(chunk))
            size, = unpack(chunk, "<I")
            if chunk.tell() + size > len(payload):
                raise ValueError("ROS message passes the end of its chunk.")
            if message[b"op"] == b"\x07":
                chunk.seek(size, 1)
                continue
            if message[b"op"] != b"\x02":
                raise ValueError("Unexpected ROS bag record in a chunk.")
            number = integer(message, b"conn")
            if number not in expected:
                chunk.seek(size, 1)
                continue
            record_ns = timestamp_ns(*struct.unpack("<II", message[b"time"]))
            counts[number] += 1
            yield number, record_ns, exact(chunk, size)
        if counts != expected:
            raise ValueError("Decoded counts disagree with the ROS bag chunk index.")
        compression_counts[compression] += 1
