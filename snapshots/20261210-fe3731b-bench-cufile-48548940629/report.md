### filesize8gib / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7029 |

### filesize8gib / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7083 |

### filesize8gib / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6969 |

### imagenetish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 3716 |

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
| 1 | 6452 |

### lmcacheish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6455 |

### lmcacheish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6400 |

### tiktokish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6175 |

### tiktokish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6185 |

### tiktokish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6138 |

## cuFile vs OpenDS

### queue_depth=256, io_threads=1

| Dataset | Mode | cuFile (MiB/s) | OpenDS (MiB/s) | Speedup |
|---|---|---|---|---|
| filesize8gib | async | - | 7029 | - |
| filesize8gib | stream | 5059 | 7083 | 1.40 |
| filesize8gib | sync | 6838 | 6969 | 1.02 |
| imagenetish | async | - | 3716 | - |
| imagenetish | stream | 915 | 2982 | 3.26 |
| imagenetish | sync | 654 | 683 | 1.05 |
| lmcacheish | async | - | 6452 | - |
| lmcacheish | stream | 4796 | 6455 | 1.35 |
| lmcacheish | sync | 5663 | 6400 | 1.13 |
| tiktokish | async | - | 6175 | - |
| tiktokish | stream | 5153 | 6185 | 1.20 |
| tiktokish | sync | 5019 | 6138 | 1.22 |

