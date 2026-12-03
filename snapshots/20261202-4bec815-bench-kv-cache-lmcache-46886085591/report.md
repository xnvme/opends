## KV cache with LMCache

`lmcache bench server`, LMCache `bc2add8`, 128 requests of 512 tokens per backend. A store writes the KV cache of a request from GPU memory to the slab, a retrieve reads it back.

| `--gds-l1-backend` | Store p50 (ms) | Store p99 (ms) | Retrieve p50 (ms) | Retrieve p99 (ms) |
|---|---|---|---|---|
| opends | 23.5 | 29.4 | 12.2 | 13.0 |
| cufile | 28.3 | 34.2 | 32.7 | 34.6 |
