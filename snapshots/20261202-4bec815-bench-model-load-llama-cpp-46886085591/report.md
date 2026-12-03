## Model loading with llama.cpp

Qwen3-14B-Q6_K.gguf, llama.cpp `d9e7aec`, 5 runs per mode, each a new process from a cold page cache.

| `--load-mode` | Whole process (s) | Model load (s) |
|---|---|---|
| opends | 3.07 to 3.09 | 1.96 |
| dio | 3.41 to 3.62 | 2.21 to 2.44 |
| none | 3.96 to 4.01 | 2.80 to 2.83 |
| mmap | 6.25 to 6.29 | 5.07 to 5.11 |
