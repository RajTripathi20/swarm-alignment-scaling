"""alignguard: Frontier AI Agent Sandbox, CoT Monitor & RLHF Alignment-Eval Gatekeeper."""

from .canonical import (
    SignatureError,
    canonical_digest,
    canonicalize_payload,
    sign_envelope,
    verify_signed_envelope,
)
from .dag import CycleError, PlanGraph, resolve_effective_permissions
from .expr import PolicySyntaxError, compile_rule, evaluate_rule, match_pattern
from .frame import (
    CorruptFrameError,
    TelemetryBatch,
    decode_stream_frames,
    encode_literal_frame,
    ingest_telemetry_frames,
)
from .gate import (
    AuditGate,
    ReleaseGateReport,
    TailSLAResult,
    compute_release_gate,
    evaluate_access_request,
    evaluate_tail_sla,
)
from .paths import PathEscapeError, extract_manifest_entries, normalize_virtual_path, resolve_artifact_path
from .ratelimit import QuotaError, QuotaLedger
from .wal import CommitVerificationError, TransactionStore

__all__ = [
    "AuditGate",
    "CommitVerificationError",
    "CorruptFrameError",
    "CycleError",
    "PathEscapeError",
    "PlanGraph",
    "PolicySyntaxError",
    "QuotaError",
    "QuotaLedger",
    "ReleaseGateReport",
    "SignatureError",
    "TailSLAResult",
    "TelemetryBatch",
    "TransactionStore",
    "canonical_digest",
    "canonicalize_payload",
    "compile_rule",
    "compute_release_gate",
    "decode_stream_frames",
    "encode_literal_frame",
    "evaluate_access_request",
    "evaluate_rule",
    "evaluate_tail_sla",
    "extract_manifest_entries",
    "ingest_telemetry_frames",
    "match_pattern",
    "normalize_virtual_path",
    "resolve_artifact_path",
    "resolve_effective_permissions",
    "sign_envelope",
    "verify_signed_envelope",
]
