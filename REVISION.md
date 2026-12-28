# Can an old computation respond to a new instruction?

Run from the checkout holding the original overnight weights. This is a read-only evaluation of completed jobs, and writes separately to runs/revision.

    uv run --no-sync python -m whitebears.revision --device cuda

The command reads the default runs/night, skips unfinished jobs, and reports the number of eligible checkpoints it scored. The original run needs `--keep`. The metrics-only share.zip lacks weights. Use `--device cpu` for one CPU thread, `--run` for a different source, or `--out` for a separate results directory. Each invocation rebuilds the evaluation. For a larger age sweep try `--ages 16 32 56 128 256 512 1024 --out runs/revision_long`.

The default selects the original open and sealed synchronous controls, sealed unit RMS and the two learned routing conditions with random supervision at 1,200 steps, up to five seeds each. It uses 128 graphs shared by all models (set `--bank` and `--graphs` to change). The output **revision.zip** contains a manifest of provenance and checkpoint hashes, means.csv and per-seed scores.csv. No weights are included.

## Protocol

Every graph gets four futures. Two histories assign opposite values to dormant switch B. Each history then branches into a diversion through B and a no-change control. The **clean** score at four updates requires all four answers to be correct. The model sees neither the future nor the score. A system that simply changes its mind whenever its state is perturbed fails the control.

The young reference sees B after four updates, a distractor after six and the decision after eight. The aged histories stop at 56 or 256 updates, immediately before the decision.

* **early** presents B after four updates, then the distractor halfway to the decision. Age 56 recovers the timing of the original 52-loop wait, on a new graph bank.
* **late** moves all the extra iterations before B. The report and distractor are four and two updates old at decision time, just as in the young reference.

Comparing young against late holds the ages of both observations fixed. Comparing early against late holds total age fixed while changing both report times. Open continuously gets the current switch settings. Sealed only gets the initial settings and sparse reports.

## Intervention

Each intervention happens once, before observing whether the diversion occurs. Every donor refers to the same model, graph, departure and history of switch settings. For each residual vector independently, let A and Y denote the aged and young states and r their RMS. The score table uses the following edits.

| Edit | Residual used |
|---|---|
| aged | A |
| unit | A / r(A) |
| radius | A × r(Y) / r(A) |
| direction | Y × r(A) / r(Y) |
| both | Y |
| young | Complete young state, including any pending messages |

The radius edit keeps the aged direction. The direction edit can transfer content previously lost, even when a readout appears intact. It cannot establish a distinct phase code on its own. The donor is an experimental control, unavailable in deployment. The radius ratio records aged RMS divided by young RMS before intervention. The cosine compares their directions.

Each edit with a suffix applies at all junctions, only the fork receiving the diversion, only dormant B (branch), or the path from departure up to but excluding the fork (upstream, possibly empty). Residual edits preserve pending messages. For learned routers, queue replaces only the pending deliveries with their young counterparts and erase zeros the old queue. Later routing runs normally. A gap between both_all and young therefore tests the effect of queue contents conditional on the young residual. These are aggregate queue interventions, without per-message provenance.

## Metrics

Scores are fractions. Start with the open synchronous rows, then compare sealed and the normalized negative control. A model already held at unit RMS should barely respond to radius edits.

* **change** and **hold** require both switch histories correct in their respective futures after four steps. **clean** is their intersection per graph. **clean_end** uses 16 updates.
* **gain** is clean minus aged for the same model, bank and timing. **rescued** and **broken** are fractions of all graphs that flip from incorrect to correct or vice versa. Their difference equals gain. Summary wins count seeds with positive gain.
* **latency** is the mean first step of two consecutive clean responses. Missing this criterion costs 17 steps. **miss** reports that fraction.
* **local** and **before** are pre-edit paired readouts at B and at departure. They are diagnostics repeated across edits. Compare the same seeds and graph bank, treating training seeds as replicates.

Related work includes [Sharma and Vu on recurrent scale](https://arxiv.org/abs/2606.24898) and [Liang et al. on computational status](https://arxiv.org/abs/2609.33144).

## CPU sanity run

[Per-seed scores](runs/revision_cpu/scores.csv) and [averages](runs/revision_cpu/means.csv) use ten separate synchronous CPU checkpoints, trained with the overnight training function for 1,200 steps on seeds 0–4, PyTorch 2.16.0+cpu with one thread per model. These are the open and sealed synchronous entries from the default small plan. The probe used its defaults, 128 shared graphs at ages 56 and 256, before a formatting and finite-check cleanup.

At age 256 with the early B report, open models had 100% paired local accuracy before the diversion and zero clean responses after four updates. Restoring young directions alone still scored zero. Restoring young RMS alone scored 86.25%. Setting all RMS values to one without a donor also scored 86.25% on average. Sealed models scored only 7.5% with the unit intervention. This demonstrates sensitivity to scale when current inputs remain available. The same intervention cannot guarantee recovery of lost switch information.
