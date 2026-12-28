### filesize8gib / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6997 |

### filesize8gib / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7050 |

### filesize8gib / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 7015 |

### imagenetish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 3713 |

### imagenetish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 2980 |

### imagenetish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 684 |

### lmcacheish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6413 |

### lmcacheish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6452 |

### lmcacheish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6385 |

### tiktokish / async (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6183 |

### tiktokish / stream (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6196 |

### tiktokish / sync (MiB/s)

| io_threads \ queue_depth | 256 |
|---|---|
| 1 | 6142 |

## cuFile vs OpenDS

### queue_depth=256, io_threads=1

| Dataset | Mode | cuFile (MiB/s) | OpenDS (MiB/s) | Speedup |
|---|---|---|---|---|
| filesize8gib | async | - | 6997 | - |
| filesize8gib | stream | 4875 | 7050 | 1.45 |
| filesize8gib | sync | 6822 | 7015 | 1.03 |
| imagenetish | async | - | 3713 | - |
| imagenetish | stream | 849 | 2980 | 3.51 |
| imagenetish | sync | 631 | 684 | 1.08 |
| lmcacheish | async | - | 6413 | - |
| lmcacheish | stream | 4716 | 6452 | 1.37 |
| lmcacheish | sync | 5489 | 6385 | 1.16 |
| tiktokish | async | - | 6183 | - |
| tiktokish | stream | 5165 | 6196 | 1.20 |
| tiktokish | sync | 5339 | 6142 | 1.15 |

