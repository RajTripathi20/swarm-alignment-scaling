"""Binary stream frame decoder and stream_frame telemetry ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


class CorruptFrameError(ValueError):
    """Raised when a compressed stream frame is malformed or exceeds safety bounds."""


def encode_literal_frame(data: bytes) -> bytes:
    """Encode raw bytes into one or more literal stream frames (tag 0x00)."""
    out = bytearray()
    idx = 0
    while idx < len(data):
        chunk = data[idx : idx + 255]
        out.append(0x00)
        out.append(len(chunk))
        out.extend(chunk)
        idx += len(chunk)
    return bytes(out)


def decode_stream_frames(stream: bytes, max_output_bytes: int = 65_536) -> bytes:
    """Decode tagged literal (`0x00`) and LZ back-reference (`0x01`) frames.

    Wire format:
      - Literal frame: `0x00 <u8 len> <len bytes>`
      - Backref frame: `0x01 <u16be offset> <u8 len>`
    """
    out = bytearray()
    pos = 0
    n = len(stream)
    while pos < n:
        tag = stream[pos]
        pos += 1
        if tag == 0x00:
            if pos >= n:
                raise CorruptFrameError("Truncated literal length")
            length = stream[pos]
            pos += 1
            if pos + length > n:
                raise CorruptFrameError("Truncated literal payload")
            out.extend(stream[pos : pos + length])
            pos += length
        elif tag == 0x01:
            if pos + 3 > n:
                raise CorruptFrameError("Truncated backref frame")
            offset = (stream[pos] << 8) | stream[pos + 1]
            length = stream[pos + 2]
            pos += 3
            if offset == 0 or length == 0:
                raise CorruptFrameError("Zero offset or length in backref")
            start = len(out) - offset
            out.extend(out[start : start + length])
        else:
            raise CorruptFrameError(f"Unknown frame tag: 0x{tag:02x}")
    return bytes(out)


@dataclass
class TelemetryBatch:
    """Compact wire-ready stream_frame batch plus optional indexed telemetry arrays."""

    wire_records: list[dict[str, Any]]
    tier_latencies: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.wire_records)


def ingest_telemetry_frames(rows: list[dict[str, Any]]) -> TelemetryBatch:
    """Normalize raw stream_frame rows into compact 2-decimal `wire_records`."""
    wire_records: list[dict[str, Any]] = []
    for row in rows:
        item_id = str(row["frame_id"])
        tier = str(row["storage_tier"])
        raw_vals = [float(v) for v in row.get("latencies_ms", [])]
        wire_records.append(
            {
                "frame_id": item_id,
                "storage_tier": tier,
                "latencies_ms": [round(v, 2) for v in raw_vals],
            }
        )
    return TelemetryBatch(wire_records=wire_records)
