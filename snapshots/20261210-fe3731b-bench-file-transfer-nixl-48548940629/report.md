## File transfers with NIXL

`nixlbench`, NIXL `781ea97`, between GPU memory and one file, 8 blocks in a request and 4 requests in flight. MiB/s.

| Block size | OPENDS read | GDS read | OPENDS write | GDS write |
|---|---|---|---|---|
| 64 KiB | 3898 | 2334 | 5752 | 5495 |
| 128 KiB | 7120 | 3779 | 6814 | 6777 |
| 256 KiB | 7126 | 5518 | 6704 | 6684 |
| 512 KiB | 7102 | 7053 | 6644 | 6639 |
| 1 MiB | 7121 | 7040 | 6645 | 6650 |
| 2 MiB | 6753 | 6772 | 6818 | 6814 |
| 4 MiB | 6765 | 6300 | 6690 | 6578 |
| 8 MiB | 6845 | 6846 | 6642 | 6634 |
| 16 MiB | 6913 | 6808 | 6669 | 6661 |
