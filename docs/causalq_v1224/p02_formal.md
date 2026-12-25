# P02 · DINOv3-L formal source screening

The [smoke acceptance](p02_smoke_acceptance.json) covers the seven jobs at
e2ca6f82d9e502c04970bd885507254c23764c07. Across 3,707 C requests there
were no fallbacks. Reload and input checks passed. Replay on GPU was not
bitwise identical. Across the jobs the largest absolute loss discrepancy
was 0.048611 and the largest trainable parameter discrepancy was 0.000620
(rounded up). Smoke weights are never used for formal training.

## Released jobs

Use [the formal manifest](../../configs/v1224/p02_formal.json) and
[the accepted view recipe](../../configs/v1224/p02.json). The latter pins
the common revised scale slots. Historical A4 uses different geometry, so
I0 is trained from scratch. All six arms use seed 0, DINOv3-L, A4 dynamic
writes at layers 12/16/20/24, Mask2Former with auxiliary weight 0.1, and the
40k AdamW schedule. Each step draws four GTA5 training sources and two
supervised views per source. The 22,469 training IDs also define the F
donor pool. No target domain is accessed.

| Order | Arm | Second view per image |
|---|---|---|
| 1 | I5 | P 1/2, F 1/4, C 1/4 |
| 2 | I0 | P |
| 3 | I3 | P 2/3, F 1/3 |
| 4 | I4 | P 2/3, C 1/3 |
| 5 | I1 | F |
| 6 | I2 | C |

The operator explicitly requests either all six jobs or one named arm
with `bash scripts/run_v1224_p02_formal.sh "$sha" all` or the arm ID in
place of `all`. Use the original SCS environment. The launcher locks the
output for this release. The output path is
`/root/autodl-tmp/outputs/CausalQ_DG/v1224/P02/formal/<sha>/`.

## Recovery and selection

The atomic latest.pt commit binds the optimizer, schedule, RNG, cursor,
latest 1k records, accumulated block statistics and digests of earlier
logs and candidates. Resuming the same release verifies those files,
regenerating any interval interrupted before commit. Full per-step files
remain in blocks/<end>/train.jsonl. Every 10k an independent compact
candidate is saved. Each job has 160,000 source draws and 320,000 views.

Immediately after each completed job, reuse the SCS native-resolution
source evaluator on all 2,497 GTA5 holdout images. Selection progress
persists every 32 images. Choose the highest unrounded mIoU at 10k, 20k,
30k or 40k with earlier step breaking ties. Retain all four files and
their hashes. Re-running the command verifies completed work and uses
existing progress. Do not import a checkpoint from a different release.

The return contains per-block statistics, four integer confusion matrices
and selection for each job, runtime details, logs and checksums. Confirm
six jobs and 240,000 updates before reporting I5 minus I0, I3 and I4.
Results are exploratory source-domain scores from one seed. Target
evaluation and P03 are outside this release.
