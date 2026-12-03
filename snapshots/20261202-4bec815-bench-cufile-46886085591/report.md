### filesize8gib / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7072 |

### filesize8gib / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7073 |

### filesize8gib / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7003 |

### imagenetish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 3720 |

### imagenetish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 2975 |

### imagenetish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 682 |

### lmcacheish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6452 |

### lmcacheish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6450 |

### lmcacheish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6414 |

### tiktokish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6198 |

### tiktokish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6185 |

### tiktokish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6134 |

## cuFile vs OpenDS

### queue_depth=256, io_threads=1

| Dataset | Mode | cuFile (MiB/s) | OpenDS (MiB/s) | Speedup |
|---|---|---|---|---|
| filesize8gib | async | - | 7072 | - |
| filesize8gib | stream | 1616 | 7073 | 4.38 |
| filesize8gib | sync | 6363 | 7003 | 1.10 |
| imagenetish | async | - | 3720 | - |
| imagenetish | stream | 936 | 2975 | 3.18 |
| imagenetish | sync | 631 | 682 | 1.08 |
| lmcacheish | async | - | 6452 | - |
| lmcacheish | stream | 5051 | 6450 | 1.28 |
| lmcacheish | sync | 4284 | 6414 | 1.50 |
| tiktokish | async | - | 6198 | - |
| tiktokish | stream | 5087 | 6185 | 1.22 |
| tiktokish | sync | 2958 | 6134 | 2.07 |

