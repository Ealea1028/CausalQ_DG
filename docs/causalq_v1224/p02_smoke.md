# P02 source-view smoke release

P01 was accepted at 65a880663982094bc6c66bd0e8fcc1d0333f3181. The evidence is
[p01_final_acceptance.json](p01_final_acceptance.json). Five of six fixed
policies chose Write off at layer 20. DINOv3-L seed 0 chose static K/V.
The per-image minimum CE uses ground truth and gives an oracle bound.
The P02 baseline retains historical A4 dynamic writes at 12/16/20/24.
There is no learned controller in this release.

## Scope

The launcher takes the exact release SHA. Its only release is
[the smoke matrix](../../configs/v1224/p02.json). Use the existing P4
environment and pretrained files. Only GTA training images are decoded.
I0 checks eight REIN pairs bitwise, with the A4 recipe, trainable count,
decoder initialization, weights and runtime checked against P4.
I1 uses full-spectrum Fourier, I2 uses context, I3 draws P/P/F, I4 draws
P/P/C and I5 draws P/P/F/C with equal probability per slot. Draws use
absolute source cursors. The second crop has its own full supervision.
The overlap is used for alignment checks. No consistency loss is added.

Run DINOv3-L I5 and I1–I4, then DINOv2-L I5, separately at seed zero.
Each run takes the first 500 updates of the 40k schedule with 4 sources
and 8 views per update. Check gradients and state at 2, save at 10 and
compare continuous 20 with restored 10 plus 10. The replay reads samples
individually without workers and collates four for the same gradient update.
It checks the tensor and trace digest, action and LR. Record the largest
loss and trainable parameter deviations for local review. Restore the
continuous branch for step 21. Count 3,000 prefix updates and 60 additional
replay updates across the six jobs. Do not count any as formal training.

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
