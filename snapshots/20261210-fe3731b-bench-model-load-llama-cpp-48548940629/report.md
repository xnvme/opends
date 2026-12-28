## Model loading with llama.cpp

Qwen3-14B-Q6_K.gguf, llama.cpp `d9e7aec`, 5 runs per mode, each a new process from a cold page cache.

| `--load-mode` | Whole process (s) | Model load (s) |
|---|---|---|
| opends | 3.13 to 3.14 | 1.94 to 1.96 |
| dio | 3.44 to 3.56 | 2.19 to 2.29 |
| none | 4.01 to 4.03 | 2.78 to 2.79 |
| mmap | 6.30 to 6.33 | 5.06 to 5.08 |
