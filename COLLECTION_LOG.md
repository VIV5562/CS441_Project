# Training-set collection log

**Finished:** 2026-11-22 00:28 (Delta time), on NCSA Delta, NVIDIA A100-SXM4-40GB (39.5 GiB usable).

| file | rows | partition | notes |
| --- | --- | --- | --- |
| `data/pilot.jsonl` | 24 | gpuA100x4-interactive | seed 999, 2026-11-21 19:36 |
| `data/train_s104.jsonl` | 359 | gpuA100x4-interactive | 19:44 – 20:39 |
| `data/train_s103.jsonl` | 385 | gpuA100x4-interactive | 20:40 – 21:35 |
| `data/train_s102.jsonl` | 371 | gpuA100x4-interactive | 21:39 – 22:34 |
| `data/train_s101.jsonl` | 372 | gpuA100x4-interactive | 22:36 – 23:31 |
| `data/train_s100.jsonl` | 363 | gpuA100x4-interactive | 23:32 – 00:28 |
| **training total** | **1850** | | pilot kept separate |

Each seed sampled 500 configs (stratified by formula estimate / card capacity) in shuffled order and measured as many as fit in a 55-minute job, so every file is a random subset of its seed's sample. Average ~9 s per config including process start-up.

The regular `gpuA100x4` partition never started any of the four jobs queued there (reason `Priority` all evening); every row came from 1-hour jobs relayed one at a time through the interactive partition by a loop running in tmux on dt-login02.

**Where the data is:** on Delta in `~/oomnet-proj/data/`. Pull it into this folder with

```
scp -r <netid>@dt-login02.delta.ncsa.illinois.edu:oomnet-proj/data .
```
