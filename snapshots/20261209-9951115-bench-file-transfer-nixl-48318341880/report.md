## File transfers with NIXL

`nixlbench`, NIXL `781ea97`, between GPU memory and one file, 8 blocks in a request and 4 requests in flight. MiB/s.

| Block size | OPENDS read | GDS read | OPENDS write | GDS write |
|---|---|---|---|---|
| 64 KiB | 3801 | 2365 | 5691 | 5665 |
| 128 KiB | 7121 | 3881 | 6756 | 6803 |
| 256 KiB | 7126 | 5589 | 6547 | 6575 |
| 512 KiB | 7118 | 7099 | 6618 | 6627 |
| 1 MiB | 7119 | 7081 | 6646 | 6665 |
| 2 MiB | 6580 | 6571 | 6586 | 6594 |
| 4 MiB | 6735 | 6169 | 6597 | 6579 |
| 8 MiB | 6836 | 6301 | 6653 | 6592 |
| 16 MiB | 6921 | 6824 | 6675 | 6664 |
