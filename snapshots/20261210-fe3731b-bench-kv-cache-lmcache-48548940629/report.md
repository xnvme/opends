## KV cache with LMCache

`lmcache bench server`, LMCache `bc2add8`, 128 requests of 512 tokens per backend. A store writes the KV cache of a request from GPU memory to the slab, a retrieve reads it back.

| `--gds-l1-backend` | Store p50 (ms) | Store p99 (ms) | Retrieve p50 (ms) | Retrieve p99 (ms) |
|---|---|---|---|---|
| opends | 24.1 | 29.7 | 12.2 | 13.0 |
| cufile | 20.0 | 25.7 | 19.2 | 20.3 |
