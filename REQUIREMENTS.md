# Requirements: num-kit

## IO lane

Declared per the io-lanes contract (2026-12-13). Lanes: `native-only`,
`io_uring`, `both` (IO behind a trait), `wasm` (pure logic, stdio, clock, fs).

| Crate | Lane | Reason |
|-------|------|--------|
| num-linalg | wasm | Pure linear algebra; no IO. |
| num-stats | wasm | Pure statistics; no IO. |
| num-timeseries | wasm | Pure time-series math; no IO. |
