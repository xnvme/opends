## KV cache with LMCache

`lmcache bench server`, LMCache `bc2add8`, 128 requests of 512 tokens per backend. A store writes the KV cache of a request from GPU memory to the slab, a retrieve reads it back.

| `--gds-l1-backend` | Store p50 (ms) | Store p99 (ms) | Retrieve p50 (ms) | Retrieve p99 (ms) |
|---|---|---|---|---|
| opends | 23.3 | 29.9 | 12.1 | 12.8 |
| cufile | 19.3 | 25.4 | 18.0 | 19.0 |
