# Five-seed Stream pilot before training resets

These are the original [147936d](https://github.com/voxathon/whitebears/tree/147936d6c2adde0055aa0613268620a78a9e38f4) CPU measurements. The source and corpus hashes in manifest.json identify the exact run. Six arms, seeds 0–4, 400 updates, 76,800 training targets per model, 64 held-out contexts of 64 bytes followed by 512 scored bytes each, standard-library docstrings. Training carries state between chunks, with no random resets or extra silence. The CSV export rounds to eight significant digits and splits dynamics by trajectory.

| Arm | Mean BPB | First prediction cost of clearing pending work at the cut |
|---|---:|---:|
| sync | 3.4408 | 0 |
| lag | 3.3966 | +0.1276 |
| fixed | 3.4048 | +0.0855 |
| learned | 3.4096 | +0.1020 |
| shuffle | 3.4541 | +0.0174 |
| free | 3.4256 | +0.0484 |

Learned won 5/5 against shuffle and sync, 2/5 against fixed and 1/5 against lag. Replaying borrowed routes at inference cost learned 0.1642 BPB on the first 32 bytes after the cut. The model uses its timing decisions. A fixed one-byte delay still had the best mean.

Four of five learned models lost essentially all between-prompt workspace variation after 2,048 silent updates. Seed 2 settled at nearly zero motion with spread 0.613 and centered effective rank near one. Inspect spread before interpreting rank, since near-zero numerical variation can still produce a positive rank. This is exploratory evidence on one small corpus.
