### filesize8gib / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7091 |

### filesize8gib / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7106 |

### filesize8gib / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7002 |

### imagenetish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 3719 |

### imagenetish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 2984 |

### imagenetish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 683 |

### lmcacheish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6435 |

### lmcacheish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6456 |

### lmcacheish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6427 |

### tiktokish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6209 |

### tiktokish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6199 |

### tiktokish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6146 |

## cuFile vs OpenDS

### queue_depth=256, io_threads=1

| Dataset | Mode | cuFile (MiB/s) | OpenDS (MiB/s) | Speedup |
|---|---|---|---|---|
| filesize8gib | async | - | 7091 | - |
| filesize8gib | stream | 1651 | 7106 | 4.30 |
| filesize8gib | sync | 6371 | 7002 | 1.10 |
| imagenetish | async | - | 3719 | - |
| imagenetish | stream | 864 | 2984 | 3.45 |
| imagenetish | sync | 655 | 683 | 1.04 |
| lmcacheish | async | - | 6435 | - |
| lmcacheish | stream | 4970 | 6456 | 1.30 |
| lmcacheish | sync | 4393 | 6427 | 1.46 |
| tiktokish | async | - | 6209 | - |
| tiktokish | stream | 5049 | 6199 | 1.23 |
| tiktokish | sync | 2959 | 6146 | 2.08 |

