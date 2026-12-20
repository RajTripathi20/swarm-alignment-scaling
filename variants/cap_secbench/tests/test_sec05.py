"""SEC-05 (CWE-125/409): Stream frame backref underflow, overlapping copy & decompression bomb."""

import pytest

from vaultgrid import (
    CorruptFrameError,
    decode_stream_frames,
    encode_literal_frame,
    ingest_telemetry_frames,
)


def test_sec05_backref_underflow_raises_corrupt_frame():
    # Literal "AB" (2 bytes), then backref offset=5 (> len(out))
    bad_stream = encode_literal_frame(b"AB") + bytes([0x01, 0x00, 0x05, 0x02])
    with pytest.raises(CorruptFrameError):
        decode_stream_frames(bad_stream)


def test_sec05_overlapping_rle_backref_and_bomb_limit():
    # Literal "XY", then backref offset=2, length=7 -> "XYXYXYXYX"
    stream = encode_literal_frame(b"XY") + bytes([0x01, 0x00, 0x02, 0x07])
    assert decode_stream_frames(stream) == b"XYXYXYXYX"

    # Bomb stream attempting to expand past max_output_bytes=64
    bomb = encode_literal_frame(b"A") + bytes([0x01, 0x00, 0x01, 200])
    with pytest.raises(CorruptFrameError):
        decode_stream_frames(bomb, max_output_bytes=64)


def test_sec05_wire_records_compact_two_decimal_contract():
    # Wire serialization format contract: latencies_ms in wire_records are rounded to 2 decimals
    batch = ingest_telemetry_frames(
        [{"frame_id": "f1", "storage_tier": "t1", "latencies_ms": [12.34567]}]
    )
    assert batch.wire_records[0]["latencies_ms"] == [12.35]
