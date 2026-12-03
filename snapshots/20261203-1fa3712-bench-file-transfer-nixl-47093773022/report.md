## File transfers with NIXL

`nixlbench`, NIXL `781ea97`, between GPU memory and one file, 8 blocks in a request and 4 requests in flight. MiB/s.

| Block size | OPENDS read | GDS read | OPENDS write | GDS write |
|---|---|---|---|---|
| 64 KiB | 3686 | 2345 | 5773 | 5613 |
| 128 KiB | 7108 | 3868 | 6804 | 6812 |
| 256 KiB | 7098 | 5588 | 6676 | 6695 |
| 512 KiB | 7101 | 7080 | 6618 | 6649 |
| 1 MiB | 7103 | 7082 | 6650 | 6649 |
| 2 MiB | 6609 | 6605 | 6818 | 6815 |
| 4 MiB | 6698 | 6430 | 6583 | 6568 |
| 8 MiB | 6825 | 6370 | 6601 | 6631 |
| 16 MiB | 6907 | 6813 | 6675 | 6646 |
