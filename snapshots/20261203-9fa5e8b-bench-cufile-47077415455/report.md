### filesize8gib / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7072 |

### filesize8gib / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7057 |

### filesize8gib / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7037 |

### imagenetish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 3709 |

### imagenetish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 2982 |

### imagenetish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 683 |

### lmcacheish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6433 |

### lmcacheish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6444 |

### lmcacheish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6415 |

### tiktokish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6206 |

### tiktokish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6204 |

### tiktokish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6141 |

## cuFile vs OpenDS

### queue_depth=256, io_threads=1

| Dataset | Mode | cuFile (MiB/s) | OpenDS (MiB/s) | Speedup |
|---|---|---|---|---|
| filesize8gib | async | - | 7072 | - |
| filesize8gib | stream | 5032 | 7057 | 1.40 |
| filesize8gib | sync | 6860 | 7037 | 1.03 |
| imagenetish | async | - | 3709 | - |
| imagenetish | stream | 986 | 2982 | 3.02 |
| imagenetish | sync | 654 | 683 | 1.05 |
| lmcacheish | async | - | 6433 | - |
| lmcacheish | stream | 4715 | 6444 | 1.37 |
| lmcacheish | sync | 5643 | 6415 | 1.14 |
| tiktokish | async | - | 6206 | - |
| tiktokish | stream | 5137 | 6204 | 1.21 |
| tiktokish | sync | 5472 | 6141 | 1.12 |

