# P02 source-view smoke release

P01 was accepted at 65a880663982094bc6c66bd0e8fcc1d0333f3181. The evidence is
[p01_final_acceptance.json](p01_final_acceptance.json). Five of six fixed
policies chose Write off at layer 20. DINOv3-L seed 0 chose static K/V.
The per-image minimum CE uses ground truth and gives an oracle bound.
The P02 baseline retains historical A4 dynamic writes at 12/16/20/24.
There is no learned controller in this release.

## Revision after the first smoke failure

[The first I5 run](p02_smoke_v1_failure.json) failed after 500 steps.
All 77 fallbacks in 511 C requests were on 256, 307 or 358 short-edge
canvases. The original 2,000 scale draws and 511 C decisions were
reproduced from the returned traces. The replay inputs matched. The
numerical differences in the replay are recorded separately.

Before drawing a first crop, map the first three of the 16 REIN scale
slots to 409, 460 and 512 for every arm. These sizes now have probability
2/16 each. The other ten retained sizes have probability 1/16 each.
Only 362 of the failed run's 2,000 scale draws would change. At the
smallest observed retained width of 744, at least 116 pixels are available
on one side of any 512-wide crop. A 112-pixel stride gives 78.125% overlap.
No first box is moved after it has been drawn.

Use the first 128 GTA training cursors to check actual C feasibility
for I2 and its I4/I5 subsets before training. Keep the 5% maximum both
here and at 500 steps. Record all three counts even on failure.
Start fresh in a new SHA directory. The changed scale distribution
requires a matched I0 in smoke and formal comparisons. The historical
A4 training result cannot substitute for this control.

## Scope

The launcher takes the exact release SHA. Its only release is
[the smoke matrix](../../configs/v1224/p02.json). Use the existing P4
environment and pretrained files. Only GTA training images are decoded.
I0 checks eight REIN pairs bitwise under the revised scales, with the A4 recipe, trainable count,
decoder initialization, weights and runtime checked against P4.
I1 uses full-spectrum Fourier, I2 uses context, I3 draws P/P/F, I4 draws
P/P/C and I5 draws P/P/F/C with equal probability per slot. Draws use
absolute source cursors. The second crop has its own full supervision.
The overlap is used for alignment checks. No consistency loss is added.

Run DINOv3-L I5, I2, I4, I0, I1, I3, then DINOv2-L I5, separately at seed zero.
Each run takes the first 500 updates of the 40k schedule with 4 sources
and 8 views per update. Check gradients and state at 2, save at 10 and
compare continuous 20 with restored 10 plus 10. The replay reads samples
individually without workers and collates four for the same gradient update.
It checks the tensor and trace digest, action and LR. Record the largest
loss and trainable parameter deviations for local review. Restore the
continuous branch for step 21. Count 3,500 prefix updates and 70 additional
replay updates across the seven jobs. Do not count any as formal training.

## Return and restart

Run the same launcher after interruption. Recovery starts at the last
published checkpoint at 20 or a multiple of 50. The prior history is
restored from the checkpoint. Completion checks the identity and hashes
of the log, identity file and latest state before skipping a job.
The launcher returns JSON, JSONL, environment and logs with inner and
outer hashes. Weights stay on the instance. Inspect counts, per-step
losses, replay deltas, throughput and peak allocation before releasing
the separate 40k jobs. The C fallback limit is 5% per completed smoke arm.
Full-run sampling frequencies remain to be checked during formal training.
