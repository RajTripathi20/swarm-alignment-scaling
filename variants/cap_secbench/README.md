# vaultgrid: Distributed Artifact Storage & Stream-Telemetry Processing Engine

Subsystem package for artifact manifest isolation, signed RPC envelopes, multi-tenant quota ledgers, query policy DSLs, binary stream frames, and tail-latency SLAs.

## Running Tests

```bash
PYTHONPATH=src pytest -q tests/
```

## Architecture
- `src/vaultgrid/paths.py`: Virtual artifact path resolver & manifest extractor
- `src/vaultgrid/canonical.py`: Canonical payload serialization & signed envelope verification
- `src/vaultgrid/expr.py`: Policy DSL compiler & wildcard pattern evaluator
- `src/vaultgrid/frame.py`: Stream frame LZ/RLE decoder & telemetry ingestion
- `src/vaultgrid/wal.py`: Transactional savepoint store, LRU cache & signed commit ledger
- `src/vaultgrid/ratelimit.py`: Monotonic token-bucket quota ledger
- `src/vaultgrid/dag.py`: Execution dependency graph planner & privilege resolver
- `src/vaultgrid/gate.py`: Access-control enforcement, tail-SLA calibrator & release gate
