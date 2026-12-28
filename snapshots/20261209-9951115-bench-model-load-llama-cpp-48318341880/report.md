## Model loading with llama.cpp

Qwen3-14B-Q6_K.gguf, llama.cpp `d9e7aec`, 5 runs per mode, each a new process from a cold page cache.

| `--load-mode` | Whole process (s) | Model load (s) |
|---|---|---|
| opends | 3.13 to 3.15 | 1.95 |
| dio | 3.44 to 3.67 | 2.20 to 2.43 |
| none | 4.02 to 4.13 | 2.78 to 2.90 |
| mmap | 6.32 to 6.34 | 5.07 to 5.08 |
