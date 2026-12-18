# Method contract

## CausalQ-SCS P6 inference measurements

[Results](causalq_scs/p6_results.md) and [per-run costs](causalq_scs/p6_runs.csv)
cover the 72 GTA5-selected checkpoints. Each model runs separately on one
GPU with no optimizer updates. Use the first 16 images from the fixed GTA5
diagnostic manifest, with the inputs already on the GPU. For each mode
(512px center crop and native 1052 × 1914 slide), warm up five times on
the first image. Record 16 synchronized wall times through argmax, the
median and the peak allocated and reserved bytes. Where three seeds are
available, report the arithmetic mean of those per-run medians. Preloading
affects memory. The times exclude file I/O and host-to-device transfers.
The local acceptance entry point is `python -m tools.accept_scs_p6 CausalQ_SCS/p6`.

## CausalQ-SCS Stage 5 Anchor CQE

The independent E_cqe release compares the existing seed-0 A4 runs with
two new 40k-step runs, one per backbone. It adds the repository's existing
causal_query_effect_loss with lambda 1.0, Smooth L1 beta 1.0 and epsilon
1e-6. E_cqe uses the A4 architecture, parameter count, initialization,
paired views, task and auxiliary losses, training budget and source-only
selection protocol.

Use the final Write layer's per-class Anchor Value removal from Stage 4
to form the corresponding REIN class-score difference. The original
effect is detached. Only the styled effect receives the CQE gradient.
Use a deterministic semantic decoder forward for the effect, then restore
the decoder's training mode. Each update samples one of the union of
GT-present classes using the seed and global step. With U union classes,
I images containing the sampled class and P image/class pairs, weight
the existing CQE mean over those I images by U*I/P. The expectation
matches the existing full image/class mean and bounds the counterfactual
cost. Both sides use the same valid spatial pixels.

Verify zero initial CQE and finite gradients on the first two updates.
After GTA5 selects the weight, report Cityscapes and the paired GTA5
effect diagnostics. The first 16 images use the same intervention
definitions as Stage 4. Treat effect stability and task mIoU as separate
measurements.

The confirmation release pins the seed-0 CQE recipe digest and adds seeds 1
and 2 on both backbones. Pair the results with the accepted A4 runs for
seeds 0, 1 and 2. Use each run's GTA5-selected checkpoint for Cityscapes
and the 16-image mechanism comparison. Report absolute and normalized
Anchor-effect variance together with effect RMS and paired task deltas.

The [accepted confirmation](causalq_scs/ablation_cqe_confirmation_acceptance.json)
uses paired differences in seed order 0, 1, 2 and a two-sided Student t
interval with two degrees of freedom. GTA5 chose 30k for DINOv3 seed 0
and DINOv2 seed 1, and 40k for the other four CQE runs. The effect
statistics come from the same first 16 GTA5 images as the A4 interventions.
The 128-image memory statistics describe the hidden representation separately.

## CausalQ-SCS Stage 4 source-only mechanism diagnostics

Run the six original GTA5-locked A4 checkpoints across seeds 0, 1 and 2,
each on the first 16 images of the accepted 128-image GTA5 diagnostic
manifest. Reuse the original view and four deterministic photometric
views on the same crop. Retain the 128-image memory summaries separately.

Close each of the four Write layers in turn. On the final Write layer,
remove a GT-present class's anchor, residual, or all of its Values while
keeping the Keys and softmax denominator intact. Report per-view
deterministic semantic CE changes, normalized and raw effect variance,
and the change to the class's own semantic channel and other channels.
Save per-image records, three previews per checkpoint, and the first image
gradient decomposition across the four uses of the shared Query bank.
This diagnostic release performs zero optimizer updates and uses GTA5 only.

## CausalQ-SCS selected VPT

The selected-layer VPT control feeds independent learnable prompts into
frozen blocks 12, 16, 20 and 24. It inserts 38 prompts after CLS/registers
and before the spatial suffix. DINOv3 keeps the native RoPE grid for those
spatial patches. The block output's prompt positions are removed before
the next block and before the four REIN taps. CLS/Patch output shapes and
the decoder interface are preserved.

C_vpt uses latent width 128 and 543,744 adapter parameters. C_vpt_budget
uses width 280 and 1,189,440 parameters, within 0.41% of A4. Per-layer
projections map prompts into DINO space. Their transposes also project
post-block contextual prompts and patches for the final injected block's
auxiliary CE at weight 0.1. Log-mean-exp combines the two slots per class.
The paired GTA5 diagnostics use contextual prompt memory and patch-to-prompt
cosine softmax for responsibility. Record this operator and compare VPT
against the accepted A1/A1_budget, A3 and A4 results under the two controls.

Both backbones run seed 0, 40,000 updates, with the shared decoder
initialization, GTA5-only checkpoint selection and locked Cityscapes
evaluation. Report the 38 extra tokens at each selected block, training
throughput and peak memory from the existing training logs.

The confirmation release fixes the near-budget recipe to its seed-0 file
digest and adds seeds 1 and 2 on both backbones. It tests the prepend
mechanism at the A4 adapter budget across the existing paired seeds.
Use the accepted seed-0 VPT results and the existing three-seed A3 and A4
results for the comparison. Match decoder initialization by seed and
retain the independent GTA5 checkpoint selection for each run.

## CausalQ-SCS terminal CausalQ

The A1 controls reuse the historical grouped class bank, one-way query
cross-attention and cosine readout. They project only the final normalized
DINO Patch tokens and keep all four REIN feature taps, CLS and registers
unchanged. The decoder class, inputs, 100 decoder queries, paired initialization
and Hungarian mask losses match A0/A3/A4. Train from scratch with the released
seed and source protocol.

Both controls use 38 terminal slots (two per class), four attention heads,
temperature 0.1 and log-mean-exp class aggregation. A1 uses width 128 with
369,409 trainable adapter parameters. A1_budget uses width 256 with 1,197,569
parameters, within 0.28% of A4's 1,194,240. A4/A3 retain their accepted scores.
Report the width-matched comparison and parameter-matched comparison separately.

The branch predicts an additive log-evidence residual using a zero-initialized
tanh-bounded scalar. At inference it multiplies the REIN class scores by the
exponentiated residual before tile accumulation. The dense auxiliary objective
uses the same scores with detached REIN evidence and weight 0.1. REIN receives
its original decoder objective. The trainer logs the multiplier gradient on
step 1 and class-anchor gradient on step 2 when valid labels are present.
Neither control adds tokens to the DINO backbone sequence.

Run both backbones at seed 0 for 40,000 steps per arm with the pinned REIN
AdamW and Poly schedule. Select among 10k/20k/30k/40k on the 2,497-image GTA5
holdout, then evaluate Cityscapes val500 and 128 paired GTA5 diagnostic images.
Terminal responsibility is the cosine-score softmax over terminal slots.
Report this operator alongside SCS Write-attention responsibility and compare
the task metrics. VPT prepend remains a separate release.

The diagnostic-only recovery for terminal producer `dadcd6a` verifies the
existing GTA5 selection, locked checkpoints and complete Cityscapes progress
before running the paired GTA5 diagnostics. The recovered report records the
diagnostic commit and the original Cityscapes commit and report digest.

## Completed — Phase46 fixed-final Cityscapes evaluation

Phase45 is accepted. The checksums of all 320 archive members agree with the
returned files. Source mIoU recomputes from 19-class counts for all fifteen
models over 2,497 GTA5 holdout images each. All models pass their FP64 effect
comparison. DINOv3 UA includes 530 records from the original producer. The
twelve common PCA bases and 172 figures pass the coverage and integrity checks.
DINOv3 U0, the retained paired LoRA contrast, reaches 77.28% source mIoU
from 75.97% in L0, a +1.31 pp source difference.

Phase46 uses all fifteen final checkpoints and the frozen 500 Cityscapes val
IDs. Use native 1024×2048 frames, batch one, BF16 autocast and one full-frame
argmax per image. Target labelIds map to the nineteen train IDs; an existing
paired train-ID mask may serve when labelIds is absent. Per-image confusion
counts and exact image/label hashes support resume and independent audit.
The runner checks the same image/label identities and valid-pixel coverage
across all models. It records CUDA memory, utilization and execution time.
Phase46 completed on AutoDL with zero optimizer updates. Independent local
recomputation matched all 7,500 image records to the frozen membership,
checkpoint identities and confusion counts. The study uses the accepted source
PCA bases and figures. See the [final report](../analysis/lora_causalq_1114/REPORT.md).

## Completed — Phase45 source diagnostics and joint PCA

The first Phase45 run returned exit 130 after a stop signal. Its bundle matches
the external checksum and all five extracted members. D3 UA was still in
per-image statistics, and no model summary had completed. Observed GPU
utilization was 0% median and 2.80% mean over 3,648 samples. The last logged
progress was batch 251. Exact committed-image counts come from the AutoDL
record directory because the return bundle contains summaries and telemetry.

The continuation computes dense effect moments on the device in FP64 from
the original FP32 maps. Tiled Gram matrices reuse spatial moments for
correlations. Each model compares a real sample with the original CPU method
on the same forward. The tolerances are 1e-10 absolute and 1e-7 relative, with
exact null agreement. Valid committed D3 UA records and matching PCA caches
copy into the new run with their producer identity preserved. The run reports
image counts by producer. Twelve focused CPU tests pass. GPU numerical and
utilization measurements will be collected on AutoDL.

Phase44 B3 passes checkpoint and evidence verification for both 40,000-step
models. The archive matches its checksum, all 104 members match their extracted
files, and all 98 included file hashes agree. The 199 performance windows pass.
Median throughput is 26.84 source images/s, with median GPU utilization at 100%.
All fourteen L1 models are ready. The retained DINOv3 U0 L0 final completes
the fifteen-model source evaluation matrix.

Phase45 reads the verified final checkpoints and the 2,497 GTA5 holdout images.
The original view supplies the 19-class confusion matrix and source mIoU.
Original plus four deterministic photometric views supply Anchor, Residual and
Full effect statistics, including RMS-normalized variance, valid counts and
covariance. Query slot and class responsibility are measured on the native
grid. B1–B3 report structurally absent residuals. B2/B3 also report class-route
deletion across the frozen 128-image sample.

Joint PCA uses pre-router output and a separate common basis for each backbone
and feature layer, including an independent CLS basis. Each fit aligns the
original backbone with all seven LoRA models using matched Patch coordinates
and all five views in the 128-image sample. Dense panels show original and
photo1 for the same twelve fixed images. The panel format uses the retained
L0 segmentation only for the DINOv3 U0 comparison. The other panels show
the adapted segmentation, paired DINO features, GT and feature displacement.

AutoDL stores per-image resumable records and feature caches under the pinned
release. The return bundle contains summary JSON/CSV, shared PCA bases and
figures, runtime, telemetry and checksums. The frozen validation command uses
the pinned commit and verifies each final payload before and after inference.
AutoDL performs the real-weight and data run.
Phase46 target evaluation follows source acceptance.

## Completed — Phase44 B3 localization on both backbones

B2 is accepted: two40000-step finals,total80000. Its last invocation skipped
both completed models (0 new updates); two original attempts contain80000,
194/194 original performance windows pass,median27.6864 source images/s,
GPU median100%,memory max12.36%.110 archive members and102 included metadata
hashes match; all earlier finals remain unchanged. Twelve of14 LoRA models done.

Release the final B3 pair only,each fresh seed0/40000. Reuse the identical B2
head/router/zero-residual/LoRA initialization and HPI schedule. Add only the
existing weak source patch localization loss. Soft class-area targets are
normalized by valid area,255/padding ignored,class competition log-softmax.
Objective per source image is CE_original+CE_photo+0.1*mean(Lloc_original,Lloc_photo).
Existing update's0.05 per view,when summed and divided by8 source images,
implements that exact mean-view weight. A production-update regression isolates
the localization contribution and verifies0.1*mean over16 views,including an
all-ignore image. No new routing/backbone math,no CQE and no target supervision.

The B3 trainer reuses native compact model/router/AdamW/RNG/cursor validation;
frozen W0 and zero residual stay invariant. Formal steps1/20 check both LoRA
and router gradients;first forward checks Patch/CLS. Keep physical4/effective8,
rank4/alpha4/QV18-23 and80MiB/segment+3GiB conservative disk budget. Prefer2
independent workers/private MPS,save then1 on real window/OOM failure. Keep the
same accepted core-UA reference floor,not a claim of B3 speedup. Hash-pin and
lock all12 previous finals;never initialize from a trained B2/core checkpoint.
24 focused CPU checks pass in14.55s; no real local weights/data/CUDA. Next is
AutoDL formal B3 training. Return before Phase45 diagnostics/joint PCA; target
mIoU remains46. No automatic chaining and no deletion of existing states.

## Completed — Phase44 B2 on both backbones

B1 is accepted: two40000-step finals,total80000;104 archive members and98
included evidence hashes verified.194/194 windows pass,median27.7008 source
images/s,GPU median100%,memory max12.17%. Eight core finals remain unchanged.
Ten of fourteen LoRA models are complete. Keep all core/B1 states and evidence.

Release B2 only: two independent fresh seed0 models,40000 each,with frozen-zero
residual plus the existing LoRARoutedQuerySegmentor/QueryFeatureRouter. Router
seed20261031,heads8,width256,gate32,initial gamma0.1. Add routing only: U0 two-view
CE remains the objective; no CQE or localization loss. B3 waits for B2 acceptance.
Reuse the accepted native router math and preserve Patch/CLS/register features.
Check real LoRA and router gradients at formal updates1/20,W0 unchanged and
zero residual on every update/commit/restore. Save the full router/optimizer/RNG.
Retain physical4/effective8,HPI and98304 LoRA backbone parameters. Router adds
head parameters,not backbone adapters. Use80MiB per segment plus3GiB staging
for conservative full-history disk budgeting; do not delete old payloads.

Prefer two jobs,private MPS,cgroup-aware loaders;save then one on window failure
or OOM. Same accepted core-UA reference floor and GPU/wait/memory targets as B1;
no B2 acceleration claim before AutoDL. Verify and lock all ten previous finals.
Next boundary is AutoDL real B2 training. Source/PCA remain45,target metrics46.

## Completed — Phase44 B1 on both backbones

Phase43 is accepted: four D2 finals40000 each,160000 updates. All205 archive
members and197 included evidence hashes match. W0 unchanged,adapters changed,
Patch/CLS present,D3 finals preserved.403/404 parallel windows pass;median26.3044
source images/s,GPU median100%,memory max25.53%. The late failed window saves
CA39932; its final68 updates finish after fallback. Do not rerun the core models.

Only B1 is released now,following the prescribed B1->B2->B3 module order within
Phase44. Two independent fresh seed0 LoRA models,one per canonical backbone,
40000 each,total80000. Use the existing static two-slot readout with frozen-zero
query residuals; exclude that residual from AdamW. Reuse U0's two-view CE update
without CQE,router or localization. All LoRA/HPI settings and Patch/CLS contract
remain unchanged. Every native checkpoint retains the complete head,LoRA,AdamW,
RNG and absolute source cursor; verify residual-zero before updates/commits/restores.

Prefer two concurrent jobs with private MPS and actual CPU/RAM loader budgets;
save then one on OOM/performance failure. Whole-GPU targets stay median70/p1060,
wait<10%,memory<=85%,100 samples per120s window. Throughput floor is95% of the
maximum already accepted core single-UA rate23.09524 source images/s; this is a
reference floor,not a new B1 acceleration measurement. No disposable calibration.
Hash-pin all eight core finals before/after and hold their run locks; never use
trained core/L0 heads as initializers. Preserve the original L1 states and U0 L0.
16 unique focused CPU checks passed; no local real weights or CUDA. The next
boundary is AutoDL B1 formal training. Stop after B1 and return evidence before
implementing B2/B3. Source diagnostics/PCA remain45,target evaluation46.

## Completed — Phase43 DINOv2 core LoRA on accepted48GB GPU

The0177006 launch fails before weight loading or any formal update: Phase43
used the shorthand dinov2_vitl14 instead of the accepted/factory identifier
dinov2_vitl14_hpi_p16. The corrected release uses that canonical name and
checks integration-registry membership plus the actual D2 factory route
in a synthetic regression. Preserve the failed zero-step run and D3 finals.
20 focused tests pass (27.22s); real-weight/GPU verification remains AutoDL.

Phase42 completion is accepted by outer/member/201 included-metadata hashes,
six nonoverlapping attempt cursor intervals,final40000 markers/reports and their
original-donor lineage. Producer isf2ecf467f6b2f61a668e3eac4039b10753532a99;
archivead9e3cbcbb94eff994eac9a908c35359e631c4af086c3f9aaccf5b3320212bb7.
The156762 new updates plus3238 preserved steps equal160000. No tensor payload
is downloaded or loaded locally; its SHA and saved identity are pinned from
producer-validated native checkpoints. Metrics are still deferred,not invented.
Four-way-labelled median throughput24.2859 images/s versus UA21.8958 gives
1.1092 ratio;GPU median100%,lowest window p1089%,memory max0.27570. There are
428 good windows and one late failed window. Atfallback onlyCA39945 remains;
55 final updates finish without an additional120-second window. Retain that
failed performance record and the full-state continuation; no retraining is needed.

The sole active phase becomes43: DINOv2 ViT-L/14 using its accepted HPI-p16
conversion,independent fresh U0/UA/C0/CA LoRA models,seed0,40000 each,total160000.
Use the same original weight SHA from Phase39,the same98304 rank4/alpha4 Q/V
parameters in blocks18-23,and the identical CausalQ/CQE/HPI recipe. No D3/L0
trained head or adapter is an initializer. Check common initial head/adapter
digests across all four finals. D2 Patch/CLS/4maps use the existing wrapper;
its native forward and optimization functions remain unchanged. First formal
forward records Patch[4,1024,1024]/CLS[4,1024],A/B gradient checks at1/20,
unchanged frozen-base digest and changed final adapter are required.

Reuse the accepted independent-worker coordinator with explicit phase/backbone
namespaces. Existing Phase42 APIs/defaults remain42/D3. Phase43 checkpoint
identities,progress hints,completed-model skipping and packages bind43/D2 and
the exact new producer/config/freeze/policy. A foreign phase/backbone is rejected.
Only same-release Phase43 checkpoints resume; fresh starts have no donor import.
Hold GPU,new run and accepted D3 reference run locks; hash all four D3 finals
before and after D2 training,never load those trained heads into D2. Preserve
all L1 states,original donors and the retained D3 U0 L0 final.

Require the full accepted Phase42 software/driver/runtime and audited CUDA
cap8.9/SM128/BF16. Reuse physical4/effective8,raw-input two-slot prefetch and
cgroup/CPU/RAM/shm budgets. On12 cores four jobs use2 loaders/job. Measure a
new D2 single-UA120-second window after20 retained formal updates,then prefer4
with private MPS. Never use the D3 speed as D2's performance floor. Same targets:
>=95% same-D2-UA speed,GPU median>=70/p10>=60,>=100 samples,mean wait<10%,
whole-GPU memory<=85%. Save complete states before4->2->1 fallback on OOM or
performance failure; stop on other errors. No throwaway pilot or L0 training.

The initial release passed24 synthetic checks but missed the production factory
name mismatch. The corrected release passes20 focused checks including that route; the old full suite is not repeated. Next verification is AutoDL real D2 LoRA forward/backward,training
and performance inside the formal run. No local CUDA/real-weight/data work.
Phase44 B-series,45 source mIoU/variance/responsibility/joint PCA and46 target
metrics remain later phases and cannot be automatically chained by this launcher.

## Completed — Phase42 accepted original-state continuation on48GB

Recovery gate04c1d2f passes,archive SHA256
36e54ac3b781172f2cc4bd18262231427f29850e912a62a0ddafba6ec16a5c16.
All four model/AdamW/RNG transfers are equal. CA2 versus1+1 has max absolute
model/optimizer differences0,exact inputs/loss rows/RNG,and unchanged W0 and
donor payloads. Its4 engineering updates are excluded from formal training.

Use only the accepted original fa9a7b2 states868/753/866/751. Acquire GPU,new
run,and original donor run locks; workers inherit all three descriptors.
Restore the original immutable identity first,check initial-head/adapter digests,
model/AdamW/RNG equality and the absolute cursor,then write a native checkpoint
with new producer/runtime and nested original identity/hash/cursor provenance.
This migration has0 optimizer updates. Reject engineering donors,identity
mismatches,newer unreviewed source markers and regressed migrated cursors.
On same-release restart restore the new identity directly. Failed state validation
must not trigger an emergency commit under the new identity. Retain all original
and new LoRA states plus the protected D3 U0 L0 reference; no deletion is released.
Runtime must equal the full accepted new-GPU record,including driver/pip; require
capability8.9/SM128/BF16. Old historical runtime metadata remains unchanged.

The baseline is the first120-second same-GPU single-UA formal window after20
warm formal updates. Save at a full boundary and reuse this record on restart.
All baseline updates count toward UA40000. A single job need not saturate the GPU
to establish a speed reference; require>=100 telemetry samples,positive finite
rate and<=85% whole-GPU memory. The concurrent cohort must also meet original
median>=70/p10>=60,mean wait<10%,and>=95% of the measured new-GPU UA speed.
Do not apply old RTX6000D23.6064 images/s to the new GPU. Private MPS and actual
CPU/RAM/shm budgeting are reused. Prefer4,save then2 then1 on OOM/performance
failure; other errors stop for review. At12 CPU cores four jobs use8 loaders.
Independent model/adapter/head/optimizer/RNG instances remain mandatory.

The mathematical update,LoRA modules,CQE,HPI schedule and native feature forward
are unchanged. Physical4/effective8 and absolute40000 per model remain fixed.
Progress totals include original3238 once;156762 remain,engineering/migration
updates contribute0. Source/target metrics,PCA and subsequent D2/B-series stay
in their prescribed later phases. Phase42 completion requires four verified
40000-step numerical finals plus an accepted whole-GPU cohort window. The
AutoDL performance claim remains pending. Local verification:18 focused tests
(6.42s),CPU synthetic only,no repeated full suite. Stop locally for GPU execution.

## Archive — Phase42 RTX4090/48GB migration verification

Audit2c870469f336064795c901cc4a818a86e6377c1920d29a57a2d64565f1b43d10
and its extracted/nested evidence are accepted. CUDA reports RTX4090/47.37GiB,
SM128,capability8.9,BF16; CPU quota12. The four old payloads868/753/866/751
match markers and original interrupted reports,base unchanged/adapters changed,
untainted full updates,total3238. New failed reports stop at GPU identity check
before model restoration/optimization. Old4-way execution had six accepted
120-second windows at roughly33.4–33.55 source images/s and GPU median100;
the new-GPU failure is not evidence of numerical corruption or a parallel failure.

Only tools.check_lora_vgpu48_resume is released. Keep donor files/identities
unchanged and hold original run/GPU locks. Allow exactly the audited GPU/memory
and capability; require unchanged Python,Torch,CUDA,Transformers and full pip
freeze. Record new full runtime and require it stable across probe processes.
Strictly validate all four restored model/AdamW/RNG tensors and initial seed
identities. On CA alone compare two continuous with one+one resumed updates,
physical4/effective8,BF16,same absolute source inputs and40000-step HPI LR.
Existing schema validators and mathematical update functions are reused.
Tolerance remains atol1e-6/rtol1e-5 for model/optimizer/loss,native RNG and inputs
must match exactly. Original W0 hashes must remain unchanged. Probe weights
are never eligible for formal continuation; original3238 progress stays fixed.
This gate executes4 engineering updates and zero formal updates,with a600s cap
per process. No source/target metrics or target-data access occurs. No local
real weights/checkpoints/images are loaded. Formal cross-SHA/runtime provenance
and same48GB speed acceptance are released only after this GPU evidence returns;
do not relabel donor runtime or apply the84GB throughput floor to the new GPU.

## Archive — Phase42 parallel execution revision

User requests maximizing the RTX6000D84GB instance and authorizes fresh restart
instead of migrating the old0277d1e progress. Preserve that old run and all L0
reference/evidence; write a new SHA-specific parallel output. Four independently
adapted D3 core models retain the exact40000-step,HPI,CausalQ/CQE,micro4/effective8
recipe. Only scheduling/input resources/observability change. No LoRA/head/math
module or optimizer/loss implementation is changed.

New tools.train_lora_phase42_parallel owns one GPU/run lock and launches up to4
workers before waiting. Workers inherit lock descriptors and own process groups;
stop peers on any failure,checkpoint only full untainted updates,and retain the
same absolute source cursor/RNG on restart. The optional worker execution
argument preserves the default serial API; parallel identities bind the parallel
config,policy and source freeze. Resource allocation and concurrency can change
under this same policy/SHA without altering training semantics or restarting LR.

Discover actual affinity and cgroup v1/v2 CPU/RAM limits; cap loaders at12/job,
input host budget64GiB total,pinned16GiB total,leaving runtime/model-loading RAM.
Reduce workers or preflight concurrency when host budgets cannot fit. All jobs
keep two raw-input slots and independent adapted graphs. Private MPS is attempted
with a short /tmp control path and run-owned logs; never change compute mode or
stop an external MPS server. Unavailable/failed MPS falls back to ordinary CUDA
processes and is reported. Source/runtime/base/LoRA validation remains active.

Monitor whole-GPU activity and memory once/second,not separately per worker.
After active jobs each complete20 real formal updates,start120-second windows;
use aggregate model updates/s and compare source images/s with the accepted
single-UA23.6063896381 baseline (minimum95% to allow timing noise). Require
median>=70,p10>=60,>=100 samples,mean worker wait<10%,GPU memory<=85%.
Failed windows or reported CUDA OOM save all valid progress,then reduce4->2->1;
at1 failure stops for review. Other failures stop immediately. This is bounded
adaptation during formal training,not disposable pilots. Failed faster-width
records remain in cohort_attempts; no updates from them are double-counted.
Interruption keeps chosen concurrency and successful windows for same-SHA resume.
Completed models require exact final hashes and matching reports before skipping.
Final acceptance requires four numerical/base/LoRA passes,40000 each,and an
accepted cohort window. No measured acceleration is claimed locally.

User explicitly requests avoiding unnecessary local tests: run only focused
resource budgeting,concurrent launch/failure handling,MPS ownership,cohort metrics
and frozen-contract checks plus syntax. The already-tested image-level update,
LoRA wrappers and checkpoint math remain unchanged; do not repeat old full suite.
Phase43–46 and the14-model scientific scope remain unchanged.

## Archive — Phase42 initial serial formal release

Phase41 cleanup is accepted from archive3c4ee2c98e11abd3923a092f32473b14572129a530c965798a1acb0f90cc4d94:
all9 members match extracted bytes;267 intent/deletion pairs match the frozen
allowlist exactly,remaining payload bytes0,protected D3 U0 final unchanged.
Free space40543326208 bytes; apparent deleted bytes12183196383. L0 continuation
is cancelled,not a completed320000-update cohort. Never resurrect retired states.

Only D3 U0/UA/C0/CA L1 is released now: each fresh seed0/40000 updates,total160000.
Sequential worker processes own independent original DINO bases,rank4/alpha4 Q/V
blocks18–23 adapters(98304 parameters),heads and optimizers. Static R2/alpha0,
centered C0/CA,detached original Anchor CQE only UA/CA,two summed CE views and
HPI AdamW/poly/warmup/clip remain unchanged. Never reuse a trained L0 head.
The accepted image-level update function and DINO wrappers are unchanged.
DINO remains the feature extractor; first real formal forward records Patch/CLS/
register/intermediate shapes without retaining tensors; Patch autograd must exist.
First and20th actual updates probe LoRA gradients without extra pilot updates.
Zero-initialized B permits first-step zero A; later A/B require learning signals.
Original DINO parameter versions/grad absence are checked each step and full base
hash before/after training. A failed base invariant blocks automatic recovery.

Use frozen micro4/effective source batch8/accumulation2,BF16,12 workers,two raw
input slots. Each original/photo view creates a fresh adapted graph; L0 no-grad
feature cache is forbidden. No new batched-head/migration strategy is used.
First20 formal updates warm execution,then120-second activity windows require
median>=70,p10>=60,>=100 samples,wait<.1,reserved<=85%. Save at a full optimizer
boundary and stop all remaining models on failure; no target/accuracy selection.
Checkpoint I/O is excluded from steady windows but recorded in job wall time.

Schema1 compact recovery contains all head/buffers and all LoRA tensors,AdamW,
Python/NumPy/Torch/CUDA RNG,absolute step/source cursor and next LR. Validate full
model/optimizer coverage and latest two checkpoint hashes before restoring.
Never save a tainted partial optimizer update; existing immutable paths cannot
be overwritten. No cross-SHA identity migration is released. All1000-step L1
segments remain under a full-history50MiB/segment+2GiB budget (about10GiB for
four fresh models); do not assume future rolling-GC savings. Keep complete finals.
Coordinator owns GPU/run locks; workers are in owned process groups. Ctrl+C
requests the active worker to stop at a full step; a60-second fallback kills only
its owned group. Workers inherit lock descriptors and stop at a full update if
the coordinator exits, preventing an orphan from racing a replacement writer.
Verified completed finals are skipped without recounting prior invocation
updates. Package includes lightweight JSON/CSV/TXT/log tails and SHA
references to raw input traces; no checkpoint tensors enter Git/export bundles.
Exact complete runtime is checked against the accepted original environment.

The revised14-model scope remains. Phase43=D2 core L1,44=both backbones B1/B2/B3
L1,45=14 L1 plus retained D3 U0 L0 source2497 diagnostics and joint PCA,46=final
target500 evaluation. No scientific metrics or GPU pass is claimed locally.

## Completed — Phase41 L0 retirement and revised LoRA-only study

User instruction on2026-11-17 supersedes the prior28-model budget and all further
L0 training/retention requirements. Train14 fresh seed0 L1 models: both backbones
times U0/UA/C0/CA/B1/B2/B3,40000 updates each. Keep the accepted D3 U0 L0 final
at40000 and its complete identity; do not initialize L1 from that trained head.
Preserve all metadata and historical negative results. Retire the other L0
payloads only after the stopped-run preview is returned and reviewed locally.
The current action performs zero updates, no inference and no target access.

Preview8b43af2 is now accepted: archive499eda6043b363d65ca458dd2fa36c40b567c7d2dd833decf2685a6052a14f50,
preview2e936258e214ca8cc65342397913d4eccf3ec4396fd554f5bcf8145b342f940c.
All268 records match the prior accepted inventory exactly; D2 stays27000 and
D3 stays40000. Freeze267 explicit payload paths, bytes, payload/marker hashes
in phase41_retirement_apply_freeze.json. Only that reviewed preview is released
for apply; its total is12183196383 bytes. The accepted D3 U0 final remains
45629949 bytes at SHA4277325e6bc61a9174d9bcdafeb8272db1a541d1500bfd3231b08922c85a6e34.
No L1 runner is released in this cleanup phase; require the apply report and
protected-final recheck before starting Phase42 implementation/execution.

tools.retire_lora_l0 checks original run/GPU locks and live L0 controllers/workers,
canonical paths/no redirects or hard links, every marker identity and payload
hash, and the accepted byte-exact protected D3 U0 final. Preview changes no run
files. Apply needs the reviewed preview SHA; it rechecks the complete candidate
set before deleting individual state.pt files. Preserve complete markers and
archive their content in the manifest; write retirement tombstones and durable
per-file journal. Partial failure is retryable against the same approved plan.
L0_RETIRED.json disables the new baseline-resume controller; all old L0 launch
instructions are inactive. Do not launch the old frozen trainer after retirement.
Unknown/engineering files, datasets, pretrained weights, converted D2 weights,
environments and historical studies are outside this cleanup's deletion scope.

Phase42 remains D3 core L1,43 D2 core L1,44 B1/B2/B3 L1 only,45 source diagnostics
and joint PCA,46 fixed-final target evaluation. Phase45/46 cover14 L1 models and
the one retained L0 reference. HPI settings,effective batch8,LoRA injection,
CausalQ/CQE and original Patch/CLS semantics are unchanged. L1 needs independent
adapted backbone graphs and cannot reuse the L0 no-grad feature cache. Only D3
U0 has a matching trained L0/L1 contrast; other missing contrasts are N/A,never
replaced with historical scores. Within-L1 U0/UA/C0/CA/B1/B2/B3 contrasts remain.
Original-versus-adapted PCA uses the unchanged pretrained backbone itself, so
deleting other L0 heads does not remove its original-feature reference.

## Archive — Phase41 original-producer baseline continuation (cancelled)

31615a8 archive/members/child reports and raw baseline CSV verified. Baseline
1.1284314 cohort ticks/s,GPU median82,p10 75,111 samples,wait.0001047,
reserved2.5816GB,unchangedW0 and exact recovery. Combined16 has the same failed
old/new state metrics as batch8, including C0 max model1.7751e-6 and optimizer
max1.6807e-5. No threshold changed; all new head8 paths rejected. Completed656
engineering head updates,zero formal updates. Original candidate set is closed.

Select only the qualified original execution profile. Resume the original exact
training commit1af6b2e against the existing run and immutable states; D3 finals
are skipped by the original coordinator. D2 each27000->40000,52000 new formal
updates,320000 cumulative at completion. No new initialization, scheduler warmup,
engineering-state reuse or cross-SHA checkpoint identity rewrite.

New tools.resume_lora_baseline is orchestration only. It holds original GPU/run
locks, rejects live original workers and validates clean original producer plus
85 frozen source identities. Check all marker identities and the latest two
payloads/head (SHA,schema,head/AdamW/RNG/source cursor); refuse missing/corrupt,
regressed or orphan states. Permit only same-identity already-advanced progress,
never retrain D3 finals. Require conservative space with all payloads retained.
Inspect the exact old runtime in a disposable process, then launch the original
coordinator in its own process group. Controller SHA and training producer SHA
are separate metadata. Interruption terminates only that owned process group;
resume uses real committed boundaries. A stale final report cannot certify
completion. Record per-controller committed delta from initial/final totals,
not stale reused per-invocation fields from the completed D3 report.
No data/weights/GPU training locally; source2497 diagnostics and PCA stayPhase45,
target500 stays46. No cleanup apply or assumed disk-saving budget is introduced.


## Archive — Phase41 original candidate-set completion (negative new paths)

Returned27ab906 archive/extracted bytes, child/parent reports and raw baseline
telemetry independently checked. Baseline1.1431547 cohort ticks/s,median83,p10 77,
112 samples; both halves meet activity targets. Repair batch8 self-recovery and
input/feature checks pass, but all heads fail old/new AdamW max-abs; C0 also
fails model state at1.7751e-6. Gradient relativeL2=.0008586–.0009700 is within
its separate engineering bound and does not override the stricter state gate.
664 completed engineering head updates,zero formal updates. No migration accepted.

Stop adding reduction mechanisms. Only finish the original three-strategy set:
unchanged baseline and the pending combined16, skipping already rejected batch8.
--complete-original-comparison requires --repair-conv-reduction, coordinator mode,
and an exact hash match of the existing repaired module. The normal full-matrix
entrypoint is preserved. A contemporaneous baseline creates the same-input/state
reference and timing control; the pending candidate keeps the identical head8,
frozen backbone16 and native VJP code. Original numeric/performance thresholds,
300-second process cap and4096-tick bound remain unchanged; no extra strategy.
Any failure still stops the remaining run; local review must decide whether the
only eligible original baseline should complete the remaining formal training.
No automatic formal resume or cleanup apply is included in this check.


## Archive — Phase41 convolution reduction repair (migration gate failed)

Hash-verified ff9ce07 report: all four RNG/source cursors match; one-step model
max abs<=6.9477e-7, but conv exp_avg differs up to6.5081e-5. Norm/query tensors
and second moments pass the original allclose. This localizes the observed
failure to decoder conv first moments, consistent with BF16 gradient-reduction
rounding; moment-derived gradients alone are not causal proof.

Controlled native CPU AMP tests reject per-image FP32 summation: legacy
single-image forwards share an autocast parameter cast across a four-image
backward graph. Preserve per-image native VJPs, sum in the original low dtype
within groups4, then cast to FP32 parameter accumulators; include bias and
preserve input-gradient dtype. Batch8 forward, GroupNorm, dropout, per-image
loss, source pairing, clip/LR/AdamW and frozen backbone stay unchanged.
The optional --repair-conv-reduction flag applies only to new batch8/combined16
paths; default APIs and the baseline retain previous execution. No LoRA/L1 use.

Native VJPs rebuild each single-image convolution graph during backward. This
is a correctness-preserving computation tradeoff, not dummy load; all its cost
is included in steady end-to-end timing. No throughput improvement is assumed.
Reuse the same three candidate definitions and original numeric/performance
thresholds under one bounded repaired check. Max300s/process and4096 total
engineering cohort ticks each;20 warmup then120s steady. Preserve every failed
attempt, original27000 states and D3 finals. No formal progress or GC apply.
Comparators now retain complete per-head numeric metrics on failure without
weakening allclose, hard max-abs or clipped-gradient bounds. Real GPU validation
and local acceptance remain mandatory before any migration.


## Archive — Phase41 read-only state diagnosis (accepted for analysis)

Returned ee70c3e archive/extracted bytes, child/parent JSON and raw baseline
telemetry independently checked. Baseline131 timed ticks/120.3609 seconds,
1.08839 cohort ticks/s, GPU median79/p10 70. Baseline and batch8 self recovery
are exact for every head/RNG; input hashes match; batch8 features relativeL2=0.
The old/new comparison stops at U0 AdamW: reported greatest difference
5.942303687334061e-05 exceeds frozen atol1e-6/rtol1e-5. Full old/new metrics for
all heads were not exported. Combined16 not run;620+16=636 completed engineering
head updates,zero formal updates. No inference of successful migration or new
speedup. The original strict gate remains unchanged.

Release only tools.diagnose_lora_batch_states, CPU-only read-only existing
baseline/batch8 one-step prefix27001 analysis versus pinned formal27000. Verify
returned marker identities and SHA before loading own state; validate head/AdamW
coverage/schema/cursor/LR, then report all named parameter and moment differences
without aborting at the first non-close tensor. Report RNG/source pairing and
first-moment-inferred clipped-gradient differences. The latter are approximate
reconstructions from rounded state, not saved gradients or causal proof. No
forward, optimizer step, GPU replay, precision change, threshold relaxation or
cleanup. Original states stay pinned; diagnose before choosing an execution fix.


## Archive — Phase41 D2 L0 execution comparison (failed migration gate)

Returned archive/extracted bytes and full inventory accepted: D3 four heads40000,
D2 four heads27000,total268000 committed updates; no local payload replay.
Originals remain pinned. Only D2 engineering comparison is released; no formal
cursor advancement, migration apply or cleanup. D3 finals are not retrained.

Three paths: old backbone4/head1/accumulation2; backbone8/head8/accumulation1;
view-major frozen backbone16/head8/accumulation1. CPU head4 isolates correctness.
New module preserves existing public APIs/frozen source. CE averages each image's
valid pixels; CQE averages GT-present classes per image; two CE views sum then
average8 images. Reuse native Dropout2d per-image under original absolute-position
and view RNG. Independent optimizers, centering, original reference detach and
one clip/step remain unchanged. No L1 or B-series mechanism changes.

Each candidate loads protected27000 states, compares2 continuous versus1+1
recovery, with4 engineering cohort ticks/16 head updates. Baseline records model,
AdamW and clipped-gradient snapshot; new paths compare the same two-step endpoint,
exact input/RNG and all Patch/CLS/register/four-layer feature metadata. Thresholds
are predeclared in phase41_batch_release.json. Engineering checkpoints use separate
identity/output; no formal migration guard is bypassed. Reload protected states
fresh before20 warmup ticks and120-second steady measurement. Total<=4096 cohort
ticks including correctness work,<=300-second complete worker process-group cap.
Unknown interrupted work stays unknown/lower bound. Record two non-overlapping
steady subwindows, utilization, data wait, visible/reserved memory and four-head
throughput. Local review must confirm numeric/recovery/W0 invariants, median70,
p10 60,samples100,wait<10%,reserved<=85% and nonregressing throughput before any
formal profile migration. The original effective source batch8/40k schedule stays.


## Archive — Phase41 stopped-run inventory (accepted)

The user stopped the original Phase41 run before requesting execution changes.
Only a read-only AutoDL inventory is released now. It locks the original run and
GPU coordination lock, rejects active original training processes and redirected
paths, verifies every complete marker/payload SHA before loading our own trusted
schema1 checkpoint on CPU, and reconstructs only the head schema without DINO.
Validate producer1af6b2e/config/profile/freeze, full head keys/shapes/finite state,
AdamW group coverage/moments/absolute steps/LR, all RNG providers and source cursor.
CUDA RNG is checked structurally and hashed, not restored or replayed on GPU.
Archive actual per-head committed steps, latest two/common/final protections,
partial/orphan files and existing reports; all payloads remain pinned. Missing
run directories fail; absence of a complete checkpoint means zero verified
committed updates, never recovery of unsaved in-memory progress. Corrupt latest
segments remain errors even when older states validate; no silent fallback.
No batch migration, throughput claim, cleanup apply or renewed formal training
is authorized by this inventory release. Their implementation follows returned
inventory review under the revised local plan8.4/8.5 and11.3/11.4. Historical
Phase39/40 acceptance and the original frozen Phase41 implementation remain intact.

## Original frozen Phase41 core L0 formal source training (stopped)

Phase40 at432ab4a is accepted from archive/file byte equality, all12 candidate
reports, independent raw telemetry reduction and predeclared selection. Its4063
engineering updates remain disposable. Four workloads select micro4, effective8,
accumulation2,two input slots,12 workers,packet8,prefetch2; GPU median91–97%,
p10 88–96%,23.6064–27.1483 source images/s. These are L1 measurements, not L0 ETA.
See experiments/LORA_CAUSALQ_1114/phase40_performance_acceptance.json.

Only Phase41 is released: DINOv3-L/16 then DINOv2-L/14 HPI-p16, four independent
fresh seed0 U0/UA/C0/CA L0 heads each,40000 optimizer updates/head,total320000.
All original DINO parameters are frozen; no LoRA or router is instantiated.
Common a/e initialization, static R2,alpha0,temperature.07,logsumexp and decoder
256/dropout.1 remain unchanged. C0/CA center residuals; UA/CA add only Anchor CQE
with detached original reference and coefficient1. Both views' CE are summed,
then averaged across8 source images. HPI AdamW/poly/warmup/clipping are unchanged.

Each cohort tick extracts16 image views in four physical-batch4 forwards under
no-grad BF16, then reuses the exact features for four independently optimized
heads. This L0-only cache rejects LoRA/trainable backbones or changed inputs or
features; independent-forward CPU comparisons are exact. Four updates are counted
per full cohort tick; actual backbone views16 versus logical model views64.
Absolute-position per-view RNG and canonical source stream remain unchanged.
CPU cohort recovery checks complete RNG, all head parameters and AdamW states.

Immutable compact checkpoints every1000 updates include complete head/buffer,
optimizer,RNG,source cursor, runtime/config/freeze/base identities and SHA256.
Independent head commit markers tolerate skewed interruption; already committed
updates are skipped on replay. A partially failed update's head is never saved.
Logs distinguish in-memory updates from durable committed updates. Every worker
attempt retains its own input-ID/CPU-metadata hash trace, telemetry and report.

L0 activity was not measured in the L1 calibration. After20 real formal ticks,
measure120 active wall seconds including input waits; exclude checkpoint pauses
only. Require GPU median70,p10 60,at least100 samples,data wait<10%,reserved<=85%.
Failure commits safe progress and stops for local review before the next backbone;
no discarded pilot, score selection or automatic retry after that stop. Normal
interruptions resume immutable markers under the same exact producer commit.
Only GTA5 source22469 is trained. Source2497 mIoU, five-view anchor/residual
variance and query responsibility wait forPhase45; target500 evaluation waits
for46. Their current fields are null, not estimated. Freeze hashes normalize
text CRLF toLF to bind identical Git content on Windows and Linux.

## Archive — Phase40 source-only UA/B3 performance calibration (accepted)

Recovery at db4ed7f is accepted from returned archive/JSON/marker/comparison
bytes: both backbones model/AdamW max error0, all RNG and actual input tensor
hashes identical, base digests unchanged. Local checkpoints were not replayed.
The old D3 failure is confirmed Python/NumPy-only; Torch/CUDA matched.
See phase40_resume_acceptance.json; prior failed records remain unaccepted.

Release only bounded performance-check:2 backbones x UA/B3 x3 candidates,
microbatch1 serial, microbatch4/8 double input prefetch, effective source batch8.
12 workers, prefetch2, packet8; shared-memory-limited hosts use the existing
bounded thread fallback. No adapted features/graphs are shared or cached.
Each candidate has20 warmup updates, at least120 seconds steady measurement,
a300-second isolated process-group cap and4096-update ceiling. All heads and
engineering updates are disposable; formal training remains unreleased.

LoRA-specific B3 routing reuses the existing A-transpose(AV), gate/gamma and
0.05 localization term on each view. It retains CLS/register metadata through
dataclass replacement; historical frozen routing file bytes remain unchanged.
Default UA update and strict loss APIs retain their prior behavior. The
performance-only source path uses equivalent FP32 CE/CQE static reductions
after CanonicalInputStream CPU checks valid trainIds/nonempty crops, avoiding
per-image GPU boolean/dynamic-selection synchronization. CPU value/gradient
and microbatch tests cover these execution changes. No new scientific loss.

BF16 physical-batch feature and first-update clipped-gradient drift use
predeclared Phase33 engineering tolerances(atol.1,rtol.05,relativeL2.02).
These are batch-migration tolerances, not weakened zero-adapter or recovery
checks; first-update trainable parameters still use1e-6/1e-5. No score-based
profile selection. Require median GPU activity70,p10 60,data wait<10%,reserved
<=85% actual memory and speed above batch1; select lower memory within5% speed
tie. Sampled CUDA phase times, 1Hz activity/power and snapshot cost are separate.
Returned measurements and the selected profile are accepted; see the active
Phase41 contract above. Target access remains forbidden.

## Archive — Phase40 fresh-process recovery (accepted at db4ed7f)

### Original recovery contract and initial failure

First attempt at2cfbb3b is NOT accepted: DINOv3 continuous/prefix/resume workers
completed8 disposable updates, but the parent rejected final RNG equality;
DINOv2 was never started. Returned actual input tensor hashes, per-step losses
and base digests match. Checkpoints remain remote, so numeric state errors were
not independently replayed locally. The original auditor reached the RNG guard
after model/optimizer comparisons; their max errors were not exported.

The configuration seeded Torch but omitted independent-process Python and
NumPy initialization. Revision2 seeds Python/NumPy/Torch before data/model work
and before any restore. Restore remains last and is never reseeded afterward.
Strict RNG equality and numeric tolerances are unchanged. A read-only audit of
old hash-verified checkpoint RNG components accompanies a new isolated run;
exact old mismatching providers await that returned evidence. Full current
model/optimizer/RNG comparisons are exported even if the RNG guard rejects.
No failed test or evidence is removed. Phase40/throughput remain unaccepted.

Phase39 is accepted from hash-verified returned report/log/archive bytes.
Both DINO weight identities match history; all24 adapter matrix gradients per
backbone are finite and positive. No local weight replay or mIoU inference.
See experiments/LORA_CAUSALQ_1114/phase39_acceptance.json.

Release only resume-check: two UA L1 engineering models, effective source batch8,
microbatch1/accumulation8, HPI AdamW1e-4/wd1e-5/norm0/poly.9/min1e-6 and linear
1500-step warmup ratio1e-6. Per-image CE terms are summed across views; original
Anchor reference is detached; photo CQE differentiable. Every sample/view uses
an absolute-position head dropout RNG scope, preserving microbatch pairing.

Compare three independent processes per backbone:4 continuous updates,2 prefix
updates with an immutable compact checkpoint,then2 resumed updates. Compare
complete trainable/head state, AdamW moments/groups, complete RNG and actual
input tensor hashes; verify base weights unchanged. Total16 disposable engineering
updates,zero formal updates; only canonical GTA5 source input is read. No source
or target mIoU, no target access, no Phase41 launch. This is the recovery portion
of Phase40, not throughput acceptance. Bounded UA/B3 calibration remains pending.

## Archive — Phase39 implementation and real-weight gate (accepted)

### Phase39 original scope, 2026-11-15

Authority: LoRA_CausalQ_1114_Plan.md and user's implementation request.
Only Q/V rank4 alpha4 adapters in zero-based blocks18–23 are added; all original
DINO weights remain frozen. Adapted wrappers retain autograd despite base freeze,
with deterministic backbone eval. Patch/CLS/register outputs are distinct;
the existing three-field feature constructor remains supported.
CausalQ formulas, alpha0, static R2, centered/uncentered parameterization and
Anchor CQE remain unchanged. The new study protocol permits existing component
access without weakening legacy guards. Historical frozen routing source stays
byte-identical; LoRA-specific routing integration is deferred to Phase44.

The first AutoDL boundary is a Phase39 synthetic real-weight integration gate:
strict D2 converted checkpoint loading, HF D3 loading, exact zero-delta features,
three disposable CE+Anchor-CQE updates per backbone, gradient/base-weight audit
and random native1024x2048 Patch/CLS output. No dataset, target image/label,
formal optimizer update, source mIoU or throughput acceptance is authorized.
Engineering AdamW steps do not constitute the future HPI formal scheduler.
Fresh-process recovery, real-source effective batch8 and steady GPU calibration
remain Phase40 work after this gate. Do not run any Phase41–46 training yet.

## Completed — HPI DINOv2 study, Phase33–38

All seven seed0 models completed 40000 updates each. The seven fixed-final
Cityscapes val500 evaluations are accepted after independent integer confusion
reductions. B5 target mIoU is 62.0539%, +0.1100 percentage points versus U0.
B2 is 62.1193%. All eight predeclared contrasts and negative results appear in
the [final report](../analysis/hpi_dinov2_final/REPORT.md). This exploratory single-seed study is complete.

## Archive — Phase37 fixed-final target evaluation

Freeze all seven checkpoint files, head digests, producer SHAs, configurations and source reports before target access. Evaluate Cityscapes val500 at native 1024×2048 with BF16, batch2, argmax, and one shared backbone. Each head contributes an independent confusion matrix. Image-level records bind input file hashes and evaluation identity, allowing recovery. This phase performs zero optimizer updates. Report all eight predeclared contrasts, all seven scores and class IoUs.

## Archive — Phase36 / prediction-effect invariance and positive contribution

B4 and B5 start from identical seed0 B3-topology initializations. Each runs
40000 logical batch1 updates on the canonical GTA5 stream. An independent
absolute-step RNG samples one GT-present class, shared by both views and heads.
The off forward deletes that class's route writeback and additive readout.
It recomputes the gate and decoder from shared frozen features and replays
the on-forward dropout without advancing the primary RNG. Gradients flow
through both on views. The off probabilities are detached.

Both heads retain the two CE terms and B3 localization. B4 adds FP32 two-view
population variance of the GT-region prediction effect with weight 1. B5
adds a hinge on the signed mean effect with margin 0.02 and weight 0.1.
The fixed final heads run five-view diagnostics over all 2497 source images,
including routing and the frozen 128-image class-deletion subset. The
main-path report retains per-image/class data and equal-weight image summaries.
Target access is reserved for Phase37.

## Archive — Phase35 / anchor-only, routing and localization

Phase34 v3 ZIP and14 report files verified. The matched batch32 temporary head and RNG digests agree. Serial32/double32/double64 measured14.25/15.37/15.80 source samples/s. Choose double32 under the5% memory tie rule. Gain7.85%; steady GPU activity awaits a120-second training interval. Frozen execution uses12 workers,8-sample packets,prefetch2 and two live feature slots.

B1 zeroes/freezes query residuals after identical common initialization and keeps R=2 logsumexp. B2 adds one eight-head Aᵀ(AV) route over unique class anchors with a spatial sigmoid gate and gamma0.1, writing the same update to normalized tokens and raw layer24. B3 adds0.1 times the average of two area-normalized localization losses. Router seed20261031 is separate from common initialization and dropout.

Three independent fresh seed0 heads each train40000 logical batch1 steps with shared frozen features and1000-step recovery. Source-only final diagnostics use exact-geometry batches and original-view confusion. B2/B3 add128-image class-deletion records and routing/gate summaries. Target reporting and B4/B5 remain later phases.

## Archive — Phase34 v3 execution acceptance — 2026-11-05

The v2 baselines are complete at9243205. Both archive hashes,23 report hashes,40000 paired input ticks and two2497-image integer confusion reductions were checked. U0/UA source mIoU72.4142/72.3767%; no target access. Freeze producer/checkpoint identities as returned.

The v3 performance action uses 8-sample packets, bounded spawn/thread loading, event-controlled two-slot H2D/backbone execution and batched loss collection. CPU tests preserve input, optimizer and head RNG; source utility batches exact geometry and original-view confusion, preserving image-local FP64 statistics. This action does not run source diagnosis.

Compare v2 serial32, v3 double-buffer32 and one eligible larger batch,2 warmup+4 timed windows each, at most1024 disposable updates per head and zero formal updates. Measure checkpoint cost and distinguish short-window telemetry from eligible120-second steady telemetry. Do not treat the full v2 invocation GPU activity as training steady state. Returned evidence determines the execution strategy for future groups; U0/UA are not retrained.

## Archive — Phase34 / throughput revision v3 — 2026-11-05

The user explicitly retains effective batch1,40000 formal updates per model,
two-view objective,optimizer/LR/precision/geometry and the seven-model matrix.
Revise execution only:12 spawn workers as the measured starting point,8-source
loader packets,prefetch2 with bounded candidate4,physical backbone batches
32/64/128 (256 only when supported),and two event-controlled live GPU windows.
Each head still performs a separate optimizer step for each source sample.

Phase33 isolated backbone throughput was173.43/163.74/162.10 views/s at
batch32/64/128. It supports no automatic larger-is-faster claim. The current
producer waits for head consumption at window boundaries; real cross-window
overlap remains to be implemented and verified. Compare complete cohorts,
including data/H2D/heads and checkpoint cost,then freeze a new execution version.
Engineering targets:steady GPU-activity median80%,cohort throughput+10% versus
the old path,data wait<10%,peak reserved<=85% of visible memory. These are
unmeasured acceptance targets,not scientific selection criteria or a speed claim.

Plan section5.7 bounds the incremental performance check:at most3 complete
cohort candidates,2 warmup+4 timed full feature windows each,at most1024 disposable engineering
updates per head and zero formal updates,no mIoU/target access. Reuse accepted
weights/runtime/data;do not rerun Phase33. The temporary states never become
formal initial states. A new performance-check action/profile/release is needed;
this document-only revision does not change executable configuration or acceptance
metadata. Preserve existing producer/checkpoint identities; any execution-policy
migration requires explicit cursor/RNG/optimizer/input continuity records.

## Published — Phase34 / paired baseline cohort

Phase33 accepted2026-11-04:ZIP eac4c4f845e0b1fca964092ab8039ea07b886f0f8095f160a858b5a58cb631c1,
14 checked files,zero updates,no target access. Raw/converted weights and
runtime tensor digests,actual package/GPU identity and batch32/worker12/eager
execution are frozen in experiments/HPI_DINOV2_20261031. Compile failed and
is disabled. New common head f95c6100… differs from historical e15b11e3…;
do not claim historical initialization equality. New U0/UA remain identical.

Fresh U0/UA each40000 updates,logical batch1,two summed CE,UA Anchor CQE only,
same frozen scientific recipe. Share only original backbone features; each
head has its own optimizer,RNG,cursor and immutable1000-step compact commits.
Recovery aligns full windows and skips already committed updates per head.
Partial attempts remain as provenance; checkpoints determine committed count.
Training traces distinguish cohort ticks,per-head updates and total80000.
Only the final40000 heads receive joint source2497/five-view diagnostics.
Original-view predictions contribute mIoU once; raw/RMS-normalized effects,
correlation/cancellation,slot and class responsibilities remain distinct.
Source records commit per image and resume without replaying completed images.
Three fixed intervention example groups export once for the cohort.
No target data,additional pilot,new loss or ranking gate. B1–B5 await Phase35.

## Archive — Phase33 / HPI DINOv2 study, prepare only

Authority: 20261031_CausalQ_HPI_DINOv2_Plan.md v2 and user implementation request.
One phase only. Replace DINOv3 with HPI-CLIP's frozen DINOv2-L14 adapted to
patch16/512: bicubic FP32 kernel14→16 and spatial position37→32, no compensation,
strict state load; all other tensors unchanged. DINOv2 LN/LayerScale/CLS and
position offset0.1 remain. Decoder receives raw blocks5/11/17/23 (zero based);
query receives final normalized patch tokens. No VLM or HPI segmentation head.

Map old U0=M0 and UA scientific recipes into the independent new study.
Preserve q=a+e/R2/static/alpha0, paired summed CE and detached-original Anchor
CQE for UA only. Keep512 geometry,19 trainIds,22469/2497 split, AdamW1e-4,
poly.9/40000 and clip1. Public image APIs and all old study guards remain.

Execution now uses canonical step/view-local SHA256 seeds, randperm(seed+epoch),
spawn CPU loaders or bounded threads when shared memory is small. Shared frozen
no_grad features are normal tensors. Heads have disjoint trainable parameters,
optimizer/RNG/cursor; only frozen inputs are shared. GPU cache has at most two
live windows; CPU prefetch overlaps decoding. Extra GPU computation overlap
is deferred until timing supports it. New groups pair inputs without claiming
historical bitwise trajectories. Recovery markers commit only hashed CPU
snapshots; partially written states never advance a head cursor.

Phase33 prepare performs no optimizer steps, formal training or target access.
It returns official/converted weight hashes, strict loading, finite BF16
forward/backward, source pairing, single/paired numerical comparisons,
synthetic native target geometry,2-warmup/5-repeat physical-batch calibration,
4/8/12-worker timings, telemetry and a180-second optional compile probe.
Frozen numerical tolerances: atol0.1/rtol0.05 and relative L2<=0.02 on frozen
BF16 features. These are engineering tolerances, not segmentation criteria.
Hardware/weight/runtime identities remain null until AutoDL evidence returns.
Only prepare/status/package are executable; later training/target actions fail
explicitly. Phase34 freezes the returned identities before releasing U0/UA.

The seven planned models,280000 total future updates and all contrasts are
predeclared in the plan. B0 aliases U0. No B1–B5 mechanism is implemented now;
no source raw-variance ranking gate. All old studies and negative results
below retain their original scope. New target scores remain null.

## Completed — Phase32 / 20261020 Diagnostic Plan closed

All planned work is complete2026-10-28:four reused final models,six new
40000-update runs (240000 new updates),ten-model source diagnostics and
six new Cityscapes500 evaluations. Final producer40c73bcd6914604368c1006e6c3d7ff0e2ad2a0a.
14 returned file hashes,500-ID coverage traces and ten19-class integer
confusion reductions accepted locally;checkpoint/image replay was not local.
TargetUA/CA=66.0753/66.3220%;deltas vsU0/C0=+0.8662/+0.6622pp.
UR/CR deltas=+0.2633/-0.1212pp. Predeclared target interactions U-minus-C
are+0.2040pp (Anchor) and+0.3845pp (Residual). All models,contrasts and
class IoUs are reported in analysis/diagnostic_final_report_20261028.

Results are exploratory after prior target feedback and conditional on one
training seed. Anchor-only gains coexist with component-scale changes and
cancellation;source normalized stability does not guarantee target gain.
No mechanism identification,seed significance or source/target winner
selection claim. Frozen contracts and old negative raw-ranking evidence
remain unchanged. No additional training,pilot,seed or AutoDL job is pending.

## Archive — Phase32 / final reporting freeze after completed source diagnostics

Phase31 completed at69432981ca2cc5fa6885f4b5fbdc20ef9f3370df,six finals x2497
images,five views,zero updates,model/RNG unchanged,no target access.14
returned JSON/CSV files verified locally;per-image records/checkpoints stay
remote. Ten-model analysis reuses old Phase28 summaries and distinguishes
raw versus RMS-normalized variance,two versus five views,macro versus
GT-present and pixel-weighted statistics. See DIAGNOSTIC_PHASE31_RESULTS.md.

The originally planned six new training runs are complete (240000 updates).
Release one final target task for all UP/UF/UA/UR/CA/CR,each fixed-final40000,
500 frozen Cityscapes IDs,native1024x2048 whole-image BF16,argmax,no resize,
crop,flip,TTA or sliding. Reuse unchanged Phase26 U0/C0/CP/CF results;do not
run the old four again. Same dataset reader and metric loop as the old final
evaluation,with original per-variant centering,weights and runtime preserved.

phase32_target_freeze.json pins all ten checkpoint/source identities,complete
new recipes via config SHA,old target result hash,target membership/geometry
and predeclared source/target contrasts and interactions. No loss/weight/budget
changes,no best-checkpoint selection,optimizer,pilot or new training. Target
scores are reporting only. Prior target feedback and one-seed uncertainty
remain disclosed. After returned results,produce the complete report and stop.

## Archive — Phase31 / six completed final source diagnostics

Phase30 reports accepted2026-10-24 at61e5d64bf68e26dc22663ae5a8a9999e93e73911:
CA/CR each40000 updates/source2497;source mIoU73.8365/73.8411%. Ten returned
file hashes and integer confusion reductions checked locally;no checkpoint
or full trace replay. All six new formal runs are complete,240000 updates.
Source differences alone do not establish target gains or selective stability.

Freeze all six final checkpoint/config/head identities in phase31_freeze.json.
UP/UF/UA/UR/CA/CR reuse the Phase28 measurement loop,all2497 holdout IDs and
identical seeded original+four photometric views,with deterministic512-crop
read-only gradients. Centering comes from each original training config;
only CA/CR enable it. Keep original training producer separate from diagnostic
producer. Amplitude/raw and RMS-normalized variance,correlation/cancellation,
Query/direct Anchor gradient paths and responsibility use unchanged formulas.
Two-view compatibility variance remains separate from five-view variance.

No optimizer,updates,new losses,model selection or target access. Preserve
model/RNG checks and per-image atomic records for same-commit recovery.
Reuse Phase28 U0/C0/CP/CF and intervention examples;do not repeat them or
require whole-run/raw-data transfers. Export six summaries/class CSVs plus
manifest/checksums;raw per-image records remain on AutoDL. After results
return,analyse all ten models locally,then release Phase32 target freeze
and all six new target evaluations. No result-dependent additional training.

## Archive — Phase30 / centered matching controls

Phase29 source-only formal results accepted2026-10-24 at0a0350d025b063cca2668ab0606bd80179f13ea3:
UP/UF/UA/UR each40000 updates,2497 source images,same fresh initialization.
18 checked export files;integer confusion independently reduces to source
mIoU73.8831/73.7590/73.8529/73.8912%. No remote checkpoints/traces replayed
locally. New diagnostics and target metrics are not yet measured.

Release the previously budgeted CA/CR,centered counterparts ofUA/UR. Change
only the original centered_residuals flag and experiment identity;do not
retune losses,weights,sampling or budget. Same selective CQE update code,
repeated Anchor,FP32 Full-Anchor,style-side Anchor differentiable,detached
original reference. Fresh seed0 initialization matched to accepted C0,
not continuation of any trained model. Center only in the established
forward parameterization;no post-step projection or extra mechanism.

Freeze configs and initialization/sampling in phase30_freeze.json;40000
updates each,1000-step full recovery,fixed-final full source validation.
No repeated pilot,raw-stability ordering gate or target access. Legacy M3
guard and Phase29 freeze remain unchanged. Stop afterCA/CR;Phase31 diagnoses
all six new finals,Phase32 freezes new target reporting. Existing target
feedback remains disclosed and single-seed limitations remain.

## Archive — Phase29 / frozen uncentered formal training

Phase28 baseline diagnostics completed at1086bc36c2967bc9ff0f7480faad929b210d393f:
four variants x2497 source images,five views,zero optimizer updates. Local
acceptance verifies51 returned file hashes and source-only summary identity;
it does not replay raw per-image measurements. Raw versus RMS-normalized
variance ordering differs;neither is used to choose new configurations.
See DIAGNOSTIC_PHASE28_RESULTS.md and phase28_acceptance.json.

Release UP/UF/UA/UR only:uncentered a+e,fresh seed0 with the exact accepted
U0 head hash and original pretrained weights/environment.40000 updates each,
two-view CE weights1/1,one consistency term weight1,original normalization,
AdamW/poly/clipping/BF16/geometry/photometric distribution unchanged. UP/UF
reuse existing KL/Full-CQE updates;UA/UR use the controlled new protocol.
Anchor uses repeated anchors;Residual=FP32 Full-Anchor with BOTH style-side
paths differentiable and detached original reference. No implicit centering,
mean penalty,gradient projection,additional mechanism or target access.
Initial/final per-class query parameter norms are recorded outside training.

The exact YAMLs and initialization/sampling policy are frozen in
experiments/DIAGNOSTIC_20261020/phase29_freeze.json. Immutable1000-step
recovery includes optimizer/RNG/sampler;fixed-final source2497 validation
has no model selection. No new pilot or raw-anchor ranking prerequisite.
The launcher stops after this phase. Budget retains CA/CR for Phase30,then
source diagnostics31 and frozen target reporting32. Prior target feedback
remains disclosed;legacy M3 guard and all old records retain their meaning.

## Archive — Phase28 / new selective-stability research

Authority:20261020_Diagnostic_Plan.md plus user request to implement it.
The prior study remains closed and its negative raw-anchor ranking is retained.
The new question tests selective regularization rather than assuming anchor
is already stable. Existing Cityscapes feedback is known;new recipes will be
frozen before their target evaluation,no target-based selection or tuning.

Matrix:U0/UP/UF/UA/UR are uncentered:none/prediction/Full/Anchor/Residual;
C0/CP/CF/CA/CR are centered counterparts. Reuse old U0/C0/CP/CF checkpoints.
Phase28 releases one source-only diagnostic run;new training remains unreleased
until Phase29. Old M3 guard and frozen evidence are not weakened or overwritten.
Uncentered anchor access requires explicit diagnostic_20261020 protocol;
static/no-learned-null scope and legacy default behavior are preserved.

Same-source features produce Full=alpha*delta,Anchor=repeated anchors through
the identical head,Residual=Full-Anchor. No residual-only causality claim.
Uncentered a+t/e-t ambiguity is recorded;no post-step recentering is introduced.
Use2497 source holdout images,longedge1024/pad16,original+four seeded photo
views. FP32 maps/FP64 moments;raw population variance and per-view RMS-normalized
variance both reported,zero-energy maps null. Image-class statistics and
per-image class-macro statistics are separate;GT-present strata and counts
remain explicit. First photo seed preserves legacy compatibility;two-view
variance uses denominator4. No old artifact replay gate is required.

Correlation includes signed spatial Pearson/cosine,style deltas and the
Full variance=Anchor variance+Residual variance+2covariance identity.
Gradient measurements use deterministic512 crops,eval/autograd,no optimizer,
separate CE/photo/consistency/total terms. Composite Query gradients differ
from centered raw-residual gradients. Anchor total=via-query+direct path;
signed projections/null cases are retained. Responsibility uses native score
grid softmax over slots,GT-class/all-valid scopes,and separate pixel-weighted
usage statistics;it is not causal necessity. Only final heads are diagnosed.

Three random IDs18734/12488/08744 are fixed before image access. Actual
composite photo views and six diagnostic-only component demonstrations are
saved with seeds/parameters,original input and inverse-normalized PNGs.
Photometric tracing preserves old draw order/output. No Fourier is trained.

Per-image compressed records commit atomically and resume by exact contract,
checkpoint,source ID and file fingerprint. No updates or target access.
Successful runs return an export of summaries/CSVs/examples;raw per-image
records and original checkpoints remain remote. Check model versions/head,
RNG and gradient state before/after;do not replay repeated short GPU gates.

## Archive — Phase27 complete — accepted final comparison / study closed

Final comparison producer440fd499ae05fe883b9d08a56ddfbea993924529 returned
all four frozen final40000 checkpoints,500 target images each,zero updates.
Hash-pinned19-class integer confusion reductions reproduce target mIoU:
M0=65.20908497%,M1=65.65977427%,P1=65.76210701%,M2=65.87552967%.
All four share917018489 valid GT pixels and identical class totals.
M2 target delta vsM1=+0.21575540pp despite source delta=-0.13595782pp;
do not claim Full CQE necessarily harms DG. One seed/no significance claim.
Coverage-only trace hashes coincide but contain no prediction values;
different aggregate confusions must not be mistaken for identical outputs.

Phase25 raw anchor-stability failure still stops M3/M4 and new mechanisms.
No further remote operation is pending. This closes the existing four-model
study,not a positive validation of Anchor-CQE or every optional plan branch.
See STRICT_DG_FINAL_REPORT.md and experiments/STRICT_DG_PHASE27/closeout.json.
Prior release/freeze files retain their historical before-run state.

## Archive — Phase26 / final target reporting after hypothesis stop

Phase25 returned job0184a3d5.../checksuma1ecb2cf... verifies. Exact M1 final
checkpoint c2559a43... was used,2497 source IDs/4994 forwards/zero updates,
model/RNG unchanged per producer. Raw anchor variance0.0009380707222222419,
residual0.0000339865702574878,ratio27.6012176314;0/2497 images favor anchor.
M3 did not start. The original and formal-state results do not support the
raw anchor-stability prerequisite in this setup. Following plan46/55,stop
new consistency/necessity/diversity/prototype/geometry mechanisms. Do not
substitute RMS-normalized ordering or fabricate an M3 result. Returned
certificate bytes/ratio/provenance are locally accepted; full per-image rows
remain on AutoDL and have not been independently recomputed locally.

Completed formal M0/M1/P1/M2 seed0 checkpoints are now the fixed final study
set. Freeze each iteration40000 checkpoint/hash,architecture/recipe,weights,
and ALL evaluation choices before target access. No further training or
hyperparameter choices are authorized in this phase. Negative scientific
termination supersedes the optional M3/M4/three-seed-main-method branches;
there is no validated M3 to expand. Target outcomes cannot reopen those
branches or select a best checkpoint. Future research would be a separately
declared study,not retroactive tuning of this strict-DG comparison.

Follow plan35/36 with a separate tools/evaluate_target.py. No existing full
Cityscapes membership manifest was found. Freeze the500 val filenames from
the original PSANet authors' sample list at commitff91e4fb...,record source
URL/hash and normalize to sorted city/stem IDs. Only metadata downloaded;
no target image/label read locally. Frozen manifest SHA3960bb34... contains
frankfurt267,lindau59,munster174. Remote val must exactly match these IDs;
no on-the-fly subset generation or selection. This avoids a remote-manifest
export roundtrip while fixing target membership BEFORE metrics are read.

Final inference policy:full original1024x2048 image/GT,no resize,crop,flip,
multi-scale,TTA or sliding window. Existing ImageNet normalization,BF16,
native-patch-divisible geometry,19 trainIds/ignore255. Fail if GT resolution
is inconsistent rather than resizing labels. Same policy for all four.
Instantiate inference model only,load exact compact checkpoint plus frozen
DINO weights,verify head hash,set eval/no-grad,and never create an optimizer.
Report streaming integer19x19 confusion,per-class IoU,mIoU,500-image coverage,
manifest/commit/runtime/checkpoint identity and unchanged model/RNG.
No target CE or parameter updates. Independent CPU confusion reduction
checks metric counts. Save committed per-model results;retry only incomplete
variants on interruption. Summarize ALL four as reporting,not winner selection.
No new smoke,pilot,source census or parameter sweep is needed.

## Archive — Phase25 / trained M1 hypothesis and conditional M3 (stopped)

M2 completed40000 updates/source2497 at72b168a. Report355a4b5c... and
checksumfcfc2263... byte-verified; config/embedded metadata hashes reproduce
original checksums. Integer confusion matrix independently reproduces19
class IoUs and source mIoU0.7371820469715351,delta vsM1=-0.13595781695pp.
No target metrics or source gain; local acceptance does not imply downloading
or replaying remote checkpoints/full traces. Completed M0/M1/P1 remain fixed.

Plan section46 says stop adding losses when raw anchor stability is not
supported. The20-step engineering census failed that hypothesis; it cannot
be silently relabeled as a result for the now-complete40000-step M1 model.
Before M3,measure that final M1 checkpoint once,all2497 frozen source IDs,
same longedge1024/aspect resize+pad16,eval mode,original and fixed-ID-seed
photo view,unchanged appearance strengths. No optimizer or checkpoint changes.
Use canonical FP32 anchor effect and full-minus-anchor residual contribution.
Raw per-class population variance is mean_valid_pixels((orig-photo)^2/4).
Average19 classes per image then all2497 images,matching the earlier raw
diagnostic convention. Store per-image19-class variances and RMS magnitudes,
and report image win counts. No normalized metric substitutes for the rule.

Freeze the conditional criterion BEFORE this new census:0<A<R where A and R
are those raw macro means. Strict inequality excludes ties;A>0 conservatively
rejects zero-variance/collapsed ambiguity. This descriptive single-seed,
single-paired-style census is a source hypothesis prerequisite,not statistical
proof of semantic stability,DG performance,utility or necessity.
No separate operator handoff: if supported,the same job starts M3 immediately;
if unsupported,it returns hypothesis_not_supported_stop_new_losses with no
M3 updates. Direct --variant M3 also requires and recomputes the positive
same-commit evidence; no bypass flag is provided. Completed census is reused
on interruption recovery,not repeated before each checkpoint.

M3 is fresh seed0/full40000 updates,with the same M1 initialization and M2
CQE recipe except the component is anchor_only. Objective=CE(orig)+CE(photo)
+1*CQE(E_anchor_photo,E_anchor_orig.detach()),same L2 map normalization,
GT-present classes,valid pixels and SmoothL1(beta1). Use include_anchor=True
and repeat each anchor across R2 query slots with the existing head; canonical
effect is alpha*anchor_delta before base addition. Two backbone forwards per
update,additional head computation only. No direct residual consistency or
Full CQE/Prediction KL/necessity loss. Shared projections can still change
residual contribution indirectly; preservation is not guaranteed by this API.
Retain original CE,AdamW,style,geometry,source split,40000-step schedule,
1000-step schema2 recovery and fixed-final full source evaluation. No pilot,
new figures,census replay of old state,weight sweep or target access.

## Archive — Phase24 / original Full CQE control M2 (completed)

P1 completed40000 updates and all2497 source holdout images at268fda1;
source mIoU=0.7384414154795075,delta vsM1=-0.01002096615 percentage points.
Returned report9e029d79... and checksumfa22fa5a... verified, including exact
config and reserialized embedded metadata hashes. Independent integer
confusion reduction reproduces19 class IoUs and mIoU. Same seed0 initial
head,splits,weights/runtime as M0/M1. This is a single-seed source result;
prediction consistency has not shown a source gain. No target access.
Full checkpoints/traces remain on AutoDL, not locally replayed.

Next follows plan M2: centered M1 plus ORIGINAL Full CQE as a control, not
Anchor-CQE or a claim that effect invariance helps. Fresh seed0/full40000
updates, same backbone/query/style/optimizer/geometry and source membership.
Objective = CE(original)+CE(photo)+1.0*CQE(E_photo,E_original.detach()).
E_full is the public get_query_effect(output),alpha*full_query_delta_logits
before adding base logits. It is not prediction logits or an anchor-only
effect. No alpha detachment or effect recomputation via BF16 logit subtraction.

Reuse causal_query_effect_loss unchanged: cast maps to FP32,mask ignore
pixels,L2-normalize each class map over ALL valid spatial pixels,spatial sum
of SmoothL1(beta1),average over GT-present class maps. Class presence chooses
channels; it does not restrict each channel's map to its GT class region.
Reference original effect is detached; original CE backward releases its
graph before photo CE+Full CQE backward. Two backbone forwards per update,
same train-mode dropout. Alpha starts0 as before; first Full CQE can be0.
No prediction KL,Fourier,learned null,diversity or necessity penalty.

Lambda_cqe1 and beta1 match the existing original CQE reference recipe.
With one actual style view,the effective weight is1,with no legacy two-view
/2 divisor and no search. This normalized training objective must not be
confused with the raw-variance stability hypothesis. Trace records raw CQE
loss,effective weight and total objective. Existing schema2 recovery every
1000 updates and fixed-final2497-image source evaluation are retained.
No independent GPU smoke/pilot/census/readiness job is required.
Anchor-CQE/M3 and target evaluation remain later phases.

## Archive — Phase23 / P1 prediction-consistency control (completed)

Phase22 M0/M1 completed40000 updates each at2537653. Byte-pinned returned
reports and original checksum file match; integer19x19 confusion matrices
independently reproduce all class IoUs and mean IoUs over2497 source images.
M0=0.7388616266688862,M1=0.7385416251410031;M1-M0=-0.0320001528 percentage
points. Same initial head hash,split,weights,runtime and budget. Local
acceptance covers returned reports/confusion counts; full traces/checkpoints
remain on AutoDL. This single-seed source comparison establishes neither a
centered-query gain nor target-domain performance. No target access occurred.

P1 follows plan section27: M1 plus prediction consistency. Fresh seed0
initialization,40000 optimizer updates and every common recipe setting stay
fixed. Objective = CE(original)+CE(photo)+1.0*KL(p_original.detach()||p_photo),
T=1,FP32 KL mean over non-ignore GT pixels. This reuses the existing
prediction_consistency_kl; no new effect loss, learned null, Fourier view,
attention mechanism or additional forward pass. Backpropagate original CE,
release that graph, then backpropagate photo CE+KL using the detached original
prediction. Both views retain the same train-mode dropout as M1.

Nominal lambda_pred=1,T1 come from the existing prediction-control recipe;
there is only ONE style view here, so its effective KL weight is1 (no legacy
two-style-view /2 factor). This definition is frozen before target access;
no weight search. Trace logs unweighted KL,effective weight and total loss.
Old M0/M1 updater behavior and APIs are preserved by an optional runner
update function. Existing schema2 sampler/RNG recovery,1000-step snapshots,
frozen backbone and final-only2497-image source validation are reused.
Metadata records P1 objective,accepted baseline report hash,exact Git commit
and environment; initial head must match the accepted pair. No new readiness
or GPU short-run gate. The next remote action is the full P1 formal run.

## Archive — Phase22 / formal M0-M1 seed0 (completed)

The user explicitly assumes the pending verification passed and requests
formal training now. Phase21 CUDA replay is assumed, not newly measured;
historical evidence stays unchanged. New Phase22 contracts authorize only
M0/M1 no-CQE seed0,40000 optimizer updates each, fresh identical task-head
initialization and the same frozen DINOv3-L weights. The only experimental
difference is M1 centered residuals. Existing deterministic CE, original/photo
views, AdamW1e-4/wd.01/clip1,40000-step PolyLR,512crop,BF16,R2/static and
source membership are retained. Workers0 matches the accepted source runner.

No repeated smoke/pilot/independent resume or analysis run is required.
Necessary guards execute within the actual training launch: exact clean Git
commit, recipe/weight/split identity, frozen backbone and resumable state.
Each1000-step segment commits immutable checkpoint+trace hashes; incomplete
attempts are preserved and ignored, losing at most999 uncommitted updates
(or1000 if interrupted before the commit marker). Recovery restores the
sampler, optimizer and all RNG states using the existing schema2 runner.
Recovery work does not count as extra committed training budget.

Select iteration40000, never best-on-target. Evaluate all2497 source holdout
images once per completed variant (long edge1024,aspect resize+pad16);
validation interval changes from500 to40000 to avoid repeated full sweeps.
Source metrics are source-only and do not establish DG performance. Target
evaluation and P1/M2/M3 remain subsequent phases; no Anchor-CQE is added while
the early raw-anchor stability hypothesis is unsupported. Old gate YAMLs
remain unauthorized and unchanged. Formal configs are under strict_dg/formal.

## Archive — Phase21 readiness, superseded by explicit user authorization

Phase20 raw/visual engineering complete at9de5b1e. The early checkpoint does
not support raw anchor stability; no Anchor-CQE/new loss. Priority4 readiness
first verifies M1 centered Static continuation using the exact schema2 source
runner, continuous8 vs fresh-process4+4. Exactly16 optimizer updates total,
no metrics, formal run, target access or checkpoint conversion. All common
optimizer/loss/style/schedule settings stay unchanged. Same seed0 source
recipe; workers0 and deterministic CE. Record semantic centered flag and
preserve complete model/optimizer/sampler/all RNG state. Require exact traces
and state across3 independent processes; CPU tests are not CUDA evidence.
Only after this gate can a separate fixed-final no-CQE M0/M1 formal release
be prepared. Do not treat engineering checkpoints as formal baselines.
All pending-transfer/analysis descriptions below are historical.

Latest Phase20 boundary: full census report verified, raw CSV/figure archive
not locally returned. Priority3 remains open for independent raw recomputation
and visual QA; next action is file transfer only. Raw anchor variance exceeds
residual on all2497 per-image19-class macros at the20-step engineering state.
Do not replace the raw hypothesis with normalized ordering or add new losses.
No formal training/target access; earlier pending-run sections are historical.

Phase20 current full-source boundary (2026-10-17): gate20 is accepted at
8500976. Same component metrics/checkpoint, now all2497 frozen source IDs
and systematic20-image visual audit.4994 forwards, no optimizer, new loss,
mIoU, target access or selection. Byte-audit/replay the accepted gate20,
keep original artifacts and model/style/RNG immutable; return full CSV/index/
figures outside Git for local review. Raw variance hypothesis is not replaced
by RMS-normalized ordering; this early engineering checkpoint cannot establish
semantic modes, DG utility or final-method validity. Earlier pending20-image
descriptions below are historical. See QUERY_COMPONENT_DIAGNOSTICS.md.

## Active boundary — Phase20 / Priority3 diagnostics (2026-10-17)

Phase19 accepted separately at 01f59e9; complete pinned report and all16
embedded rows pass the audit. Current change is analysis only: responsibility
softmax over native-grid scores, parameter geometry, full/anchor/residual
effect magnitude and paired-view variance. Responsibility is attribution,
not causal effect; slot deletion measures score aggregation only. Definitions,
missing-value handling, denominators and limits are frozen in
QUERY_COMPONENT_DIAGNOSTICS.md. No new objective, model API or training.

Next GPU gate is exactly20 filename-hash-selected source holdout samples,
fixed source-ID-based appearance seeds, original/photo, same20-step centered
checkpoint, 40 forwards and zero updates. Byte-audit both accepted upstream
runs before CUDA/data; model/RNG/original files unchanged afterward. Produce
three CSVs plus complete report. No mIoU or target access, checkpoint/method
selection, full2497 or stability/utility conclusion from this bounded gate.
All phase descriptions below are historical.

## Active boundary — Phase19 / Priority2 anchor-only components (2026-10-17)

Complete evidence update: Phase19 byte-pinned audit passes all16 rows and
trace reconstruction. Priority2 computation is accepted; no stability/utility
claim. Earlier missing-byte and launch descriptions below are historical.

Operator update: f5ca5b5 reports exit0 and exact CE replay; only terminal tails
are locally available. Full report/checksum audit remains pending. Next action
is evidence export only, not a new GPU run or Priority3. No whole-report or
scientific acceptance from incomplete rows.

Phase18 centered-query engineering is accepted with complete pinned report
and checksum. No source/target mIoU or causal stability evidence from that gate.
Its earlier pending statements below are historical. Current sole mechanism:
repeat each anchor across R slots, process through the SAME unchanged Query
Head on cached image tokens, and expose anchor-only class interventions.
Only centered Static without learned-null is supported; default forwards do
not compute anchors and legacy behavior/state keys remain unchanged.

E_full is the existing alpha*delta logit map, E_anchor is the same head with
residual=0 and R repeated anchors. E_residual=FP32(E_full)-FP32(E_anchor) is
an output-space contribution, not independent residual causality. Zero query
reference remains branch removal do(Q_c = 0), not feeding zero vectors through
logsumexp (which gives log R). Class intervention modifies only that class.
Adding/subtracting base logits in BF16 can lose low bits; preserve pre-addition
effect APIs and record that roundoff separately. No precision change to the
historical factual output. See ANCHOR_QUERY_EFFECT.md for definitions.

Next read-only AutoDL gate verifies the original 9583925 report/trace/checkpoint
hashes and model state before eight source original/photo views (16 total).
Require one backbone forward per view, finite components, FP32 decomposition
<=1e-6, exact class routing, original source CE replay <=1e-5 and unchanged
model/RNG/original files. No optimizer, training, new loss, mIoU, localization,
responsibility or cross-style stability conclusion. Those remain later scopes.

## Archived Phase18 contract

## Active boundary — Phase18 / Priority1 Centered Query (2026-10-17)

Phase17 source-development engineering is accepted with complete byte-pinned
pilot evidence. Formal training/target execution remain blocked; final target
manifest/evaluator is deferred until architecture and weights freeze. The
Phase17 descriptions below are archived, not current pending-file requests.

Current single research factor is centered residual parameterization in the
existing GroupedCausalQueryBank: e_tilde=e-mean_R(e), q=a+e_tilde. It is an
explicit opt-in defaulting false; no added parameters or changes to legacy
checkpoint keys/forward behavior. Raw residual getter stays raw; new getters
expose anchors and centered residuals. The M1 config changes only the flag and
experiment identity from strict M0. Checkpoint metadata must pin this semantic
mode because a state_dict alone does not encode it. No auto-conversion of
legacy checkpoints. See CAUSAL_QUERY_DECOMPOSITION.md for precise scope.

CPU algebra/gradient/R=1,2,3/batch/alpha-zero/roundtrip tests precede a fixed
20-update source-only AutoDL gate plus eight source compatibility samples.
Static R=2, original+photometric CE, BF16, AdamW, clip and 40k LR horizon stay
unchanged; deterministic runtime/CE uses accepted workers-0 conditions. No
new CQE/effect computation/loss, architecture selection or target access.
The checkpoint roundtrip reloads a new head with the same frozen backbone;
it is not independent-process M1 continuation or formal accuracy evidence.

## Archived Phase17 source-development contract

Latest acceptance (2026-10-17): complete pilot report/checksum bytes are now
recovered and pinned. Full contract/worker/checksum/matrix audits pass; source
runner engineering is accepted at 482ef26. Source mIoU 35.7242% remains a
500-step diagnostic, not formal M0. Earlier missing-byte descriptions below
are historical. See Phase17 pilot500_complete_review.md. No further source
pilot repeat; formal training and final target execution remain blocked.

## Active boundary — Phase 17 / Priority 0 (2026-10-17)

The user-approved `CausalQ_DG_1016.txt` roadmap begins with a repository audit
and strict-DG protocol repair. See `CODEX_CURRENT_STATE.md` and
`STRICT_DG_PROTOCOL.md`. The operator reports 24,966 complete flat-numeric GTA5
pairs and zero metadata candidates. The source split export now reports exit 0
at `57a7244`, 22469 train / 2497 holdout IDs and matching pinned hashes. The
real extracted manifests have now passed independent local hash/membership
verification and entered Git at `4314d61`. The full source-data report at
`cb52071` now passes a pinned local audit: all24966 pairs and2497 holdout
transforms valid, with62 declared scale-equivalent mismatches and no invalid
labels, unreadable/all-ignore pairs or incompatible geometry. The `b16236c`
GPU smoke's saved artifact audit now passes through the accepted c7822fd
full-source evaluator. All 2,497 holdout IDs and 1,276,971,688 valid pixels are
accounted for, independently recomputed IoUs match, eight CE replay errors are
zero, and model/RNG/original files are unchanged. Source mIoU 12.9717% is only
a 20-update diagnostic, not a formal M0 result. Exact report bytes are pinned
in Git; remote trace checksum success is in the pasted provenance, not a local
raw trace audit. See Phase 17 `source_evaluation_review.md`.

The corrected 5dc6caa deterministic CUDA continuation report is now byte-pinned
and accepted. All three independent workers pass native-CPU CE reference and
exact CUDA replay; continuous 8 equals 4+4 in trace/model/AdamW/sampler/RNG,
and final checkpoint hashes match. This is single-GPU workers-0 engineering
evidence, not formal M0 or arbitrary-worker/environment reproducibility.

The independent source-only runner pilot has now been executed: 250 updates,
checkpoint, new process continues to 500 and all 2,497 source holdout IDs are
evaluated. The partial pasted return reports exit 0 and source mIoU 35.7242%;
visible matrix/worker metadata checks pass locally. Complete root report and
checksum bytes remain pending a read-only return, not another training run.
See Phase17 pilot500_partial_review.md for evidence limits.
Selected checkpoint policy is fixed final at 500; no
accuracy threshold or best-checkpoint feedback. Absolute 40k PolyLR horizon,
Static R=2, original+photometric valid-pixel CE, AdamW, clipping and BF16 remain
unchanged. The validated deterministic CE backend is used for both training
and source CE reporting. Validation must not alter model, optimizer or any
RNG and must restore training mode. Metadata/config/Git/trace/checkpoints are
explicit. Checkpoint sampler supports epoch boundaries, tested synthetically.
Runtime stays deterministic single GPU and workers 0; config workers 4 is an
explicit pending formal-run decision. CLI has only a fixed 500-update pilot,
not a formal 40k authorization. Old tools/train.py stays blocked for strict M0.

To prevent target imports, shared label-space utilities move to label_space.py;
Cityscapes re-exports its public helpers unchanged. The new runner does not
import Cityscapes or the old trainer; source data construction uses only gta5.
Historical experiments remain unchanged. Filename fallback still cannot prove
scene independence. No centered Query, new research loss or target evaluation
in this Priority-0 integration gate. All Phase 16 descriptions below are historical.

## Phase 16 boundary

REIN transfer remains exploratory after CQE's failed accuracy acceptance.
The isolated runtime passes package pins, CUDA NMS and xformers attention.
The upstream backbone gate passes complete 343-tensor weight coverage,
feature/query shapes and adapter-only finite backward gradients at `ed3dcfe`.
The synthetic full-segmentor gate also passes at `86fb3ff`: all 30 Mask2Former
losses and head/adapter/pixel-decoder gradients are finite in float32, with
3.662 GiB peak reserved memory. Next is a bounded 20-step source-data optimizer
diagnostic using existing project GTA5 geometry/crop logic and an audited
normalization bridge. Five target center-crop predictions are compatibility
checks only; Cityscapes labels are never optimized and no mIoU is reported.
There is no CQE, checkpoint or formal training in this smoke.
The operator's 20-step trace at `17883de` is finite and exits 0; full saved-report
audit passes at `b85f105`, with normalization error `4.768e-7` and peak reserved
memory `3.881 GiB`. High norms are pre-clipping. The real-data engineering gate
is accepted, not accuracy. Next inspect pinned upstream effective data/optimizer/
schedule/evaluation settings before versioning a project source-only protocol.
Smoke settings are not exact upstream reproduction; train-ID conversion and
full Cityscapes-only evaluation must be explicit before formal training.
An accepted real-data smoke and a source-only REIN baseline are prerequisites
for any later transfer claim. The main implementation remains DINOv3 Static R=2.

The upstream protocol inventory exits 0 at `ede170c`. The adapted baseline keeps
the upstream model, photometric distortion and paramwise 40k PolyLR protocol,
with physical batch 1/accumulation 4, clip 1, workers 0, seed 0 and one retained
checkpoint. GTA5 converted `.png` train IDs must not be remapped; scale-only
alignment and valid-pixel crop fallback are declared safety deviations. Both
target dataset and metric are narrowed to Cityscapes; full original GT is kept
after input resize, unlike the earlier cropped inference smoke. Adapted data
pipelines require AutoDL acceptance before any scheduled GPU run. This is not
an exact paper reproduction or evidence of successful CQE transfer.

The adapted data gate is accepted at `b645793`. Initial scheduled accumulation
attempts `d5558e1` and `9ac1f80` failed on configuration
types lost in JSON, before source optimization. Runtime configuration must be
rebuilt from the pinned typed upstream source through the unchanged adapter,
then checked for complete JSON-value equality with the accepted report before
model/dataset construction. Saved JSON remains provenance evidence, not a
lossless executable configuration.

The corrected scheduled gate passes at `3ca6731`: 80 source microbatches and
20 accumulated optimizer updates, PolyLR checked per update, one 283,250,458-byte
compact checkpoint and exact prediction roundtrip. Peak reserved memory is
3.920 GiB. This is engineering acceptance only. Next verify standard sliding
inference/postprocessing against original Cityscapes GT and independent versus
official IoUMetric counts on five images. No target optimization or accuracy
acceptance is permitted by that short evaluation. Formal REIN training remains
deferred.

The five-image slide gate exits 0 at `59d522b`. The reported zero/low IoUs
after only 20 updates are not a successful segmentation baseline; absent-class
metric NaNs must be distinguished from non-finite logits. Before proceeding,
the saved report is hash-pinned and checked for complete original geometry.
The next bounded pilot starts fresh at seed 0, uses 2,000 source microbatches
and 500 updates with the SAME 40k-update PolyLR horizon, retains one compact
checkpoint, and diagnoses 50 original-resolution target images. Target labels
are never optimized. It is neither an exact-resume run nor formal 40k training,
and has no accuracy threshold, target checkpoint selection, or CQE mechanism.

The pilot operator reports exit 0 at `b4e292d`, with road 95.15%, building
76.04%, vegetation 81.15% and car 51.88% IoU on the 50-image diagnostic.
Many minority classes remain zero. This supports optimization feasibility,
not formal accuracy or comparison with the 500-image DINOv3 experiments.
The full saved report, trace and compact checkpoint need a read-only audit
before formal training. Disk free is 9.3 GiB; inventory cache/mount usage first.
Never delete datasets, current environments, final checkpoints or evidence.

The saved pilot audit passes at `3601ecd`: 2,000 contiguous source records,
500 updates, 50 original-resolution targets, diagnostic mIoU `0.235189`,
first/last-20 loss means `122.3003/57.5609`, checkpoint roundtrip zero and
4.217 GiB peak reserved memory. The checkpoint SHA is
`b9747a71b1871e201a7730d7b92ca1daf836c7fdc0bcf61b06bd2c9b40fbfda0`.
Cache savings are negligible and on the system overlay, not the data volume.
The next engineering gate stores source permutation/cursor/generator and
Python/NumPy/CPU/CUDA RNG with model/optimizer/scheduler state. It executes
20 source updates then replays update 21 twice from the same disk checkpoint,
requiring matching source indices, losses, parameters and optimizer state.
This is SAME-process continuation verification, not yet fresh-process resume,
bitwise CUDA determinism, target accuracy or formal 40k authorization.

The `a10c1f6` attempt FAILED at optimizer scalar comparison after 20 finite
updates and zero prediction-roundtrip error. The roundtrip loader passed the
checkpoint optimizer dictionary directly to MMEngine BaseOptimWrapper, which
pops `base_param_settings` from its input. Subsequent replay therefore lacked
the saved base LR and retained the previous branch's value. The loader now
clones optimizer/scheduler trees for every restore, rejects missing base
settings, and checks complete restored state before executing either branch.
Scalar equality and GPU tolerances are unchanged; mismatch errors include the
nested path. The corrected bounded gate PASSES at `5fee730`: loss difference
zero, parameter maximum difference `1.2759119272232056e-7`, optimizer maximum
difference `1.3969838619232178e-8`. Next two independent processes use distinct
construction seeds before restoring saved RNG/state and replaying update 21.
Snapshots include post-update RNG. This is fresh-process restore replay only,
not uninterrupted-versus-resumed equivalence or formal accuracy. No target
optimization, CQE or 40k training is introduced.

The independent-process replay PASSES at `1671f1a`: loss difference zero,
parameter maximum difference `1.7881393432617188e-7`, optimizer maximum
difference `1.0710209608078003e-8`; saved sampler and post-update RNG agree.
Next exercise a fresh-source runner with 20 updates, epoch-aware sampling and
atomic rolling saves every five updates. It keeps latest/previous only in a
new run, validates complete checkpoint serialization, then diagnoses five
original-resolution Cityscapes images. Prior artifacts remain untouched.
This is the long-run integration gate, not another accuracy experiment; formal
40k and full 500-image final evaluation remain pending its acceptance.

The runner operator returns exit 0 at `7a3a1c6` and two 283,336,151-byte files;
the saved-evidence audit was passed before the formal attempt. One fresh
source-only REIN seed-0 baseline was then permitted: 40k optimizer
updates, 160k microbatches, accumulation4, unchanged typed source protocol and
FP32. Latest/previous rolling checkpoints are saved every 1k updates; source
sampler spans epochs. Final checkpoint alone receives full 500-image original-GT
Cityscapes evaluation; no target-based checkpoint selection or CQE. Compared
with DINOv3, backbone/head/augmentation/evaluation and training exposure differ,
so a metric gap cannot isolate an adapter or CQE effect. Formal results and
arbitrary interruption equivalence remain unverified until real evidence returns.

The first formal attempt at `ef91451` stopped at the LR guard after update 1,760.
Its logged LR (`9.603104465931869e-05`) agrees with MMEngine 0.10.7 PolyLR's
`total_iters=end-begin-1=39,999`; the project-side expected schedule had divided
by 40,000. This is an implementation-check failure, not evidence of model
instability or accuracy. Preserve that partial run as failed evidence and
rerun from fresh seed-0 initialization only after the corrected schedule gate
is committed and deployed. No resume is authorized.

The corrected `d6fc52c` seed-0 run passes the read-only saved-evidence audit at
`1da98b5`: 40,000 optimizer updates / 160,000 microbatches, six complete source
epochs plus 10,204 samples, 40 checkpoint-history records, fixed-final
Cityscapes mIoU `0.656051`, and no target-label optimization. This establishes
the adapted REIN source-only reference; it does not establish CQE transfer.

The single-mechanism step adds an explicit class-specific residual branch
over the fixed REIN segmentor's 19 semantic logits. It uses a
`[class, query, channel]` bank with two queries per class, normalized similarity,
log-sum-exp aggregation, and a scalar residual scale initialized to zero. Native
Mask2Former prediction queries remain unchanged and are not assigned semantic
class identities. The intervention `do(Q_c=0)` restores only output channel
`c` to its fixed base logit. A bounded 20-update source smoke must demonstrate
finite optimization, delayed gradient flow through the zero-initialized scale,
class isolation, compact branch-only checkpoint roundtrip, and unchanged base
parameters before any matched long run or CQE loss is considered. The bounded
no-CQE smoke at `14d3e5a` reports `ok: true`, 80 source microbatches / 20
updates, finite losses, nonzero gradients for its scale, query bank and pixel
projection, unchanged frozen base parameters, zero outside-class intervention
error, and selected-class effect error `5.96e-8`. The 17,887-byte branch-only
checkpoint is hash-recorded. These are engineering observations only: there is
no target mIoU and no CQE in this run. Its saved report, trace, log and
checkpoint pass an independent audit at `161f077`: 80 unique source indices,
20 correct optimizer-update boundaries, finite trace values, and matching
report/metadata/checkpoint evidence. Next compare two fresh, identically
initialized branches on the same source examples and aligned original/
photometric views. The CQE arm adds only the existing normalized effect loss
at weight 1.0. This is a bounded 20-update engineering smoke with no target
evaluation or accuracy claim.

The first execution stopped before optimization because REIN's trainability
hook had not been activated before compact-checkpoint coverage validation. The
retry activates the hook first and checks the exact expected trainable set.
The next attempt stopped on the first microbatch because PyTorch 2.0 does not
accept tuple dimensions for `Tensor.any`; no optimizer update occurred. The
present-class mask now reduces spatial axes sequentially for runtime
compatibility, with a multi-sample/ignore-pixel regression test.

## Objective

CausalQ-DG measures and distils the prediction contribution of class-specific semantic queries across appearance-only counterfactual views.

## First implementation target

- Frozen DINOv3 ViT-L/16 image backbone.
- One-way query-to-image cross-attention; image features are not modified by queries.
- Nineteen Cityscapes classes and three queries per class.
- A base segmentation path plus a query residual path.
- A learnable residual scale initialized to zero.

## Interventions

The original image, a photometric view, and a Fourier-amplitude view must share the same geometry and label. The first implementation does not use CycleGAN or geometric warping.

## Causal effect

For class `c`, intervening with `do(Q_c = 0)` removes only the class-query residual logit. It does not rerun or alter the backbone. The initial logit-level effect is the scaled class-query residual.

## Training order

Establish a credible source-only baseline before adding queries. Then add style augmentation, prediction consistency, and CQE in separate phases so every contribution has a controlled comparison.

## Prediction-consistency control

Phase 8 keeps the accepted Query + Style setup fixed. For each photometric or
Fourier view, it minimizes `KL(P_original || P_style)` on valid label pixels.
The original-view probabilities are detached, the two style losses are averaged,
and no causal-query-effect or diversity term is enabled.

## Causal-query-effect distillation

Phase 9 defines the public logit effect as `alpha * delta_logits`. The original
view is a stop-gradient reference. Each effect map is L2-normalized over valid
pixels, and SmoothL1 distances are averaged across counterfactual views and only
the semantic classes present in the current ground-truth mask. Prediction
consistency and diversity remain disabled in this phase.

## Success criterion

The decisive comparison is CQE against prediction consistency under the same query and style setup, accompanied by reduced cross-style query-effect variance.

Cross-style query-effect variance is measured on the same original,
photometric, and Fourier views for both checkpoints. Each valid-pixel class
effect map is L2-normalized over space, population variance is computed across
the three views and summed spatially, and results are averaged only over
ground-truth-present class maps. The evaluation uses a fixed per-sample seed so
the compared checkpoints receive identical interventions.

The fixed Phase 9 result passes the variance target but fails the segmentation
target: A4 reduces normalized effect variance by 99.47% relative to A3 while
losing 2.95 Cityscapes mIoU percentage points. Both outcomes are retained; the
variance result does not override the failed accuracy criterion.

## Scaling control

The project-plan §42 scaling check starts with an isolated DINOv3-B/16
comparison against the selected DINOv3-L/16 Static R=2 model. The GTA5 source,
Cityscapes-val target, frozen-backbone training, two static queries per class,
photometric-only view, segmentation losses, crop, optimizer, schedule, and seed
remain fixed. Only the pretrained backbone, its four intermediate layer
indices, and resulting model dimensions change. Prediction consistency, CQE,
diversity, and learned-null stay disabled because those mechanisms failed their
earlier acceptance gates. A 500-step, 50-image GPU smoke is diagnostic only;
full 40k results and matched style-effect analysis are required before making
any scale claim. No other target dataset is included while its evaluation is
deferred by the user.

The ViT-B seed-0 40k trace, 80 full Cityscapes validations, and 80 checkpoints
passed audit. Its final mIoU is `0.563382` versus `0.647396` for the matched
ViT-L Static R=2 seed-0 run (ViT-B minus ViT-L: `-8.4014` percentage points).
On the same 500 validation images and deterministic original/photometric
views, normalized query-effect variance is `0.001145` for ViT-B and `0.000581`
for ViT-L; the ViT-L value is 49.2% lower. The matching class-map coverage is
6,005 per backbone. This supports the scale hypothesis for this seed pair but
does not establish a multi-seed scaling law. The audited ViT-B seed-1 run
reaches `0.555294` mIoU versus `0.669958` for ViT-L seed-1 (a gap of
`11.4664` percentage points). The seed-1 matched style-effect variance is
`0.000999` for ViT-B and `0.000620` for ViT-L, with 6,005 present-class maps
each; ViT-L is 37.9% lower. Both seed pairs point in the same direction.
The ViT-B seed-2 run passed its 40k audit and the matched 500-image effect
evaluation. Its final mIoU is `0.572957` versus `0.641193` for ViT-L;
normalized effect variance is `0.000740077` versus `0.000501017` (32.30%
lower for ViT-L). Across three seeds, ViT-B and ViT-L respectively reach
`0.563878 ± 0.008842` and `0.652849 ± 0.015138` final mIoU; the paired
ViT-L advantage is `8.8971 ± 2.3608` percentage points. Their normalized
effect variances are `0.000961160 ± 0.000204922` and
`0.000567443 ± 0.000060839`, with ViT-L lower for all three seeds. This is
evidence for a consistent two-size association in this protocol, not a
scaling law or causal proof. The original scaling question about CQE gain
remains unanswered because CQE failed its earlier segmentation acceptance
gate and was not added to the selected Static model. See the versioned
three-seed report in `experiments/BACKBONE_SCALING_STATIC_R2_3SEED/report.md`.

## Query diversity

Phase 10 composes the already implemented prediction-consistency and CQE
objectives, then adds one new mechanism: a lightweight diversity penalty on the
learned residual queries. Within each semantic class, residual queries are
L2-normalized and the squared off-diagonal cosine similarities are averaged.
The fixed weight is `lambda_div=0.01`. The class anchors and contextualized
image-conditioned query states are not regularized by this term.

The fixed Phase 10 run is numerically stable and drives the diversity loss from
`1.11e-3` to `1.07e-7`, but reaches only `0.592124` Cityscapes mIoU. Its gain
over A4 is 0.037 percentage points, below the predefined 0.2-point retention
threshold. Query diversity is therefore excluded from the final method.

## Style ablation

Phase 11 returns to the accepted A2 Query + Style objective and disables every
consistency loss. Photometric-only and Fourier-only variants are compared with
the existing combined-view A2 result. The total counterfactual supervision
weight remains `lambda_cf=1`: a single intervention receives weight 1, while
the combined run assigns weight 0.5 to each of its two interventions.

Both isolated 500-iteration smoke tests passed at commit `b0d6e14`: their
records were contiguous and finite, their objectives reconstructed exactly,
and their metadata contained no prediction-consistency, CQE, or diversity
configuration. Full-run conclusions are intentionally deferred until both
40,000-iteration variants have been evaluated on all 500 Cityscapes validation
images.

The fixed photometric-only run reaches `0.638287` final Cityscapes mIoU,
0.1324 percentage points below the combined-view A2 reference. Its best
intermediate validation is `0.641253` at iteration 30,000, but the prespecified
final-iteration result remains the primary comparison. Fourier-only reaches
`0.627076`, 1.2534 points below combined and 1.1211 below photometric-only.
The Fourier result is decisive at seed 0. The combined-versus-photometric gap
is below the project's 0.5-point repeat threshold, so those two variants must
be repeated with seeds 1 and 2 before drawing the final style conclusion.

The combined-view seed-1 repeat is numerically stable and reaches `0.651021`
final Cityscapes mIoU. Its learned residual scale is negative, which is valid
for the unconstrained alpha parameter and does not indicate instability. The
paired photometric-only seed-1 result is required before any cross-seed style
comparison is made.

Photometric-only seed 1 reaches `0.651486`, exceeding the paired combined-view
result by 0.0465 percentage points. This reverses the seed-0 ordering, where
combined led by 0.1324 points. The seed-2 pair is therefore necessary for the
prespecified three-seed mean and standard deviation.

Combined-view seed 2 reaches `0.629514` final Cityscapes mIoU. Its last logged
gradient norm is a finite pre-clipping value; the fixed max-norm `1.0` clip is
applied before the optimizer step. The run otherwise satisfies every stability
and provenance gate. Photometric-only seed 2 is the remaining paired run.

The completed paired comparison gives combined `0.640048 ± 0.010760` and
photometric-only `0.636201 ± 0.016427` final Cityscapes mIoU. The paired
combined-minus-photometric difference is `0.003847 ± 0.005987`, changes sign at
seed 1, and is too unstable to support a superiority claim. Photometric-only is
selected as the lower-cost default; combined and Fourier remain ablations.

## Query-count ablation

Phase 12 fixes the selected photometric-only style protocol and seed 0 while
varying only the number of residual queries per class: `R=1,2,4`. The existing
photometric-only `R=3` seed-0 run is the reference. Initial GPU work is limited
to 500-iteration smoke tests before any 40k run.

All three isolated smoke tests passed at commit `be450a1`. Each produced 500
contiguous finite records, exact objective reconstruction, one 50-image
validation, and one checkpoint, while preserving the intended query count and
excluding every auxiliary consistency loss. Peak reserved memory remained
between `2.434` and `2.438 GiB`. Their short-run mIoU values are diagnostic only
and are not used for model selection. Full runs proceed one query count at a
time, beginning with `R=1`.

The R=1 full run is stable but reaches only `0.603711` final Cityscapes mIoU,
compared with `0.638287` for the fixed photometric-only R=3 reference. The
3.4576-point deficit occurs despite 40,000 finite contiguous records, exact
objective reconstruction, and the intended isolated protocol, so R=1 is
retained as a negative capacity ablation. Phase 12 continues with R=2.

The R=2 full run reaches `0.643725` final Cityscapes mIoU, improving R=1 by
4.0014 percentage points and the fixed R=3 reference by 0.5439 points. Its
40,000-record trace, objective reconstruction, isolation, and 80 full
validations all pass. R=2 is the current best candidate, but selection remains
open until the R=4 result and query-behavior diagnostics are available.

The R=4 full run is also stable and reaches `0.624083`, 1.9642 percentage
points below R=2 and 1.4203 points below R=3. Final mIoU across `R=1/2/3/4`
is `0.603711/0.643725/0.638287/0.624083`; R=2 is the current leader.

The closing diagnostic uses the same 500 Cityscapes validation images and the
deterministic original/photometric view pair for every checkpoint. It reports:

- unordered within-class cosine similarity for both learned residual queries
  and contextualized queries (the latter only for ground-truth-present
  classes);
- per-query logsumexp responsibility on downsampled ground-truth-class pixels,
  summarized by entropy-based effective query count and fraction, dominant
  mean share, and mean per-pixel top-1 responsibility;
- population variance across the two views after valid-pixel L2 normalization
  of each ground-truth-present class effect map.

The common 500-image analysis selects R=2. It reaches the highest final mIoU
(`0.643725`), uses `1.91/2` effective queries, and has residual/contextual mean
cosine `0.320/0.931`. R=3 and R=4 have contextual cosine near `0.999`; their
near-uniform responsibilities therefore describe duplicated states rather than
clear specialization. R=3 has 14.5% lower cross-style effect variance than
R=2 (`7.88e-4` versus `9.03e-4`) but lower accuracy and higher query cost.
R=1 and R=4 are worse in both accuracy and effect variance than R=2. Phase 12
is complete and fixes `queries_per_class=2` for subsequent experiments.

## Query-interaction ablation

Phase 13 starts the interaction comparison from one isolated control: static
queries. It keeps the selected R=2 photometric-only protocol fixed but removes
Query-to-Image cross-attention. The grouped class anchors and residual queries
still form dense logits through the same normalized pixel/query similarity
head; only the image-conditioned query update is absent. No prediction
consistency, CQE, diversity, learned-null, or bidirectional interaction is
enabled. The existing Phase 12 R=2 result is the one-way reference.

The isolated 500-iteration Static Query smoke passes at commit `367694e`:
500 contiguous finite records, exact objective reconstruction, the intended
zero-layer interaction metadata, one 50-image validation, and one checkpoint.
Peak reserved memory is `2.258 GiB`. Its short-run mIoU is diagnostic only;
the seed-0 40k run is required for the interaction comparison.

The seed-0 Static Query full run reaches `0.647396` final Cityscapes mIoU,
0.3671 percentage points above the existing one-way R=2 reference. It has
40,000 contiguous finite records, 80 full 500-image validations, exact
objective reconstruction, and `2.258 GiB` peak reserved memory. Because the
gap is below the plan's 0.5-point repeat threshold, no interaction winner is
declared. One-way and static must be repeated as paired seeds 1 and 2 before
introducing the bidirectional control.

The first one-way seed-1 attempt at commit `367694e` stopped after 3,316
iterations because all ten random crop candidates for sample `13286` contained
only ignore pixels. A subsequent audit of all 24,966 GTA5 labels found no
all-ignore or unreadable label and a minimum full-image valid fraction of
`0.134332`, confirming a crop-sampling edge case rather than corrupt data.
Training preprocessing therefore keeps the existing random attempts but, only
when all attempts are empty, samples a real valid label pixel and constructs a
crop guaranteed to contain it. The failed run is excluded and must restart
from random initialization after GPU verification of the fix.

The repaired one-way seed-1 path passes a fresh 500-iteration GPU smoke at
commit `3860e69`: it reaches the final iteration, writes one checkpoint, and
completes a finite 50-image validation at `0.341777` mIoU. This short-run score
is diagnostic only. The original 3,316-iteration attempt remains excluded;
the formal seed-1 repeat restarts from random initialization at the repaired
commit.

The repaired one-way R=2 seed-1 full run completes at `0.628357` final
Cityscapes mIoU, with a best intermediate result of `0.637596` at iteration
23,500. All 40,000 records and 80 full validations pass. Its last pre-clipping
gradient norm is `72.1414`, but it is finite and is clipped by the fixed
max-norm `1.0` before the optimizer step. The paired Static Query seed-1 run is
required before interpreting this result.

The paired Static Query seed-1 run completes at `0.669958` final Cityscapes
mIoU, with a best intermediate result of `0.676172` at iteration 37,000. Its
40,000 finite contiguous records, exact objective reconstruction, 80 complete
500-image validations, and intended mechanism isolation all pass. Static leads
one-way by `4.1601` percentage points at seed 1, compared with `0.3671` points
at seed 0. Both paired differences favor Static, but their magnitude is highly
variable; complete the prespecified seed-2 pair before selecting the interaction
or adding the bidirectional control.

The one-way R=2 seed-2 member completes at `0.628523` final Cityscapes mIoU,
with a best intermediate result of `0.632286` at iteration 21,000. Its 40,000
records, 80 complete validations, exact objective reconstruction, isolation,
and checkpoint evidence pass. Run the paired Static Query seed-2 member before
computing the final three-seed interaction statistics or introducing the
bidirectional control.

The paired Static Query seed-2 member completes at `0.641193` final mIoU and
passes the same trace, validation, isolation, and checkpoint gates. Across
seeds 0/1/2, one-way obtains `0.633535 ± 0.008826` and Static obtains
`0.652849 ± 0.015138`. The paired Static-minus-One-way difference is
`0.019314 ± 0.019819` and is positive for every seed. Static is therefore
selected over one-way. Phase 13 continues only with the remaining planned
bidirectional self-attention control; this does not reopen the completed
Static-versus-One-way comparison.

The bidirectional control concatenates the R=2 grouped query tokens with the
DINOv3 patch tokens and applies one joint self-attention/FFN layer. The updated
query and image streams are split and used only by the additive query-residual
head; the frozen backbone and base segmentation decoder remain unchanged. This
isolates bidirectional interaction from the already fixed architecture and
losses. Its isolated 500-iteration GPU smoke passes at commit `1366716` with
500 contiguous finite records, exact objective reconstruction, the intended
metadata, one 50-image validation, and `2.455 GiB` peak reserved memory. The
short-run mIoU is diagnostic only. Run one seed-0 40k experiment before deciding
whether bidirectional interaction merits paired repeats; learned-null remains
deferred.

The Bidirectional seed-0 full run reaches `0.630394` final mIoU, 1.3332
percentage points below One-way and 1.7003 below Static. Its best intermediate
result (`0.636628` at iteration 33,000) also remains below both final
references. The deficit is outside the 0.5-point repeat band, so Bidirectional
is retained as a negative structural ablation without seed-1/2 repeats. Phase
13 is complete and selects Static interaction.

Before learned-null changes the intervention baseline, the selected Static
three-seed checkpoints undergo a zero-ablation semantic audit. For every
ground-truth-present class, the audit compares the absolute
factual-minus-zero class-logit effect inside that class's valid GT pixels with
the same effect on other valid pixels. This is a diagnostic only: it changes
neither the model nor its training objective.

The three-seed audit passes: the inside/outside absolute-effect ratios are
`2.794/3.583/2.363`, with an across-seed mean of `2.913 ± 0.619`; `86.48%` of
GT-present class maps have stronger effect magnitude inside their matching
region. This supports a learned-null comparator while not yet establishing
sufficiency or specificity.

## Learned-null intervention baseline

Phase 14 keeps the selected Static R=2 photometric-only factual path unchanged.
It adds one class-agnostic `R x D` null bank shared by all classes. A
stop-gradient SmoothL1 calibration fits its slots to the across-class centroid
of the current factual query states; this gives the null parameters an explicit
training signal without pulling factual queries toward the null. Replacing
only class `c`'s residual with the calibrated null defines
`Z_c(factual) - Z_c(null)`. Prediction consistency, CQE, diversity, effect
invariance, sufficiency, and specificity remain disabled so the new
intervention baseline is tested in isolation.

The first 500-step GPU smoke at `2882c87` is numerically healthy: all records
are finite, objective reconstruction is exact to `1.159e-7`, the learned-null
loss falls from a first-20 mean of `1.965e-4` to a last-20 mean of `2.636e-5`,
and peak reserved memory is `2.713 GiB`. A stricter isolation audit then found
that constructing the optional null bank before the factual Query Head consumed
random numbers and changed its same-seed initialization. The null bank is now
constructed only after every factual-path module, and a regression test checks
bitwise equality of all shared parameters with learned-null disabled. The old
smoke remains numerical evidence but must be refreshed on the repaired SHA
before a 40k comparison.

The repaired smoke at `d85db4e` passes: all 500 records are finite and
contiguous, reconstruction error is `1.790e-7`, peak reserved memory is
`2.713 GiB`, and the null calibration loss decreases by approximately `84.8%`.
This authorizes a single seed-0 40k learned-null run. Its segmentation metric
tests whether the added baseline leaves the selected factual path intact; it
does not by itself establish that learned-null effects are more causal.

The seed-0 run reaches `0.655364` final mIoU (`+0.7968` points versus paired
Static) with finite 40k optimization and null calibration converged to
`2.614e-13`. The next diagnostic computes zero and learned-null class-logit
effects from the same forward output and compares their localization on every
GT-present class map. This separates segmentation retention from the stronger
claim that the learned baseline yields a better-localized intervention effect.

That diagnostic is negative. Learned-null reduces the mean inside/outside
absolute-effect ratio from `3.773` to `1.845` and normalized contrast from
`0.491` to `0.205`; only `4.71%` of paired present-class maps improve. Its
outside-region magnitude also rises from `0.656` to `1.080`. Thus the improved
segmentation score is not evidence for a better causal baseline. Learned-null
is retained as a controlled negative ablation, zero remains a diagnostic, and
the project does not proceed to sufficiency/specificity optimization on this
mechanism.

## Phase 16 paired CQE smoke status

The matched frozen-REIN query-residual smoke completes at `3644785`, with
20 updates per arm over 80 identical GTA5 examples and finite branch updates.
The fixed REIN baseline is unchanged and no Cityscapes metric is computed.
This engineering check is not evidence of CQE accuracy benefit. The first
saved-artifact audit at `fa9c492` failed only because Python float64 addition
did not reproduce the producer's float32 tensor objective; the underlying
saved evidence hashes matched. The verifier now rounds reconstructed objectives
to float32 and tests that precision boundary. The v2 saved-artifact audit now
passes; do not repeat training.

The corrected saved-artifact audit passes at project revision
`f18c2c2d132eeb1411e3eaa00aff05f052c66f75`; its v2 audit JSON SHA256 is
`083191fcfe702928f89d5d346e8bcd01525fca53cafc40017bd21bd2bca957da`.
It verifies both 20-update arms, 80 identical matched source inputs, unchanged
frozen base parameters and checkpoint roundtrips. It provides no target metric
and retains `formal_training_authorized: false`; a full matched comparison is
a separate compute/experiment decision, not implied by this smoke result.

The user then authorized the formal seed-0 pair. Its first AutoDL launch at
`8c1396c` is excluded: the file-path Python entry point omitted the repository
root from `sys.path` and failed to import `tools`. This occurred before run
directory creation, data/model loading, CUDA work or optimizer updates. The
empty report and error artifacts are retained. The repaired launcher uses
module entry points and an import preflight; no scientific setting changed.

The repaired launch at `8640215` completed both arms and target evaluations.
Its report gives no-CQE/CQE mIoU `0.6501274350/0.6528875889`, hence a
preliminary CQE delta of `+0.0027601539`. Inputs are paired and the fixed REIN
base is unchanged. The first saved-evidence audit failed because its summary
check selected microbatches 1, 5, 9, ... instead of the actual accumulation
boundaries 4, 8, 12, .... This is an audit indexing bug; seed-0 must not be
retrained. Re-audit the immutable report/trace/checkpoints before interpreting
the bootstrap interval or authorizing another training seed.

The corrected audit passes at `96b193d`. Its 2000-replicate paired image
bootstrap interval for CQE minus control is `[0.0021186007, 0.0034365255]`,
entirely above zero, around the observed gain `0.0027601539`. This accepts a
seed-0 conditional improvement but does not measure training-seed uncertainty;
the CQE model also remains `0.0031634086` below the fixed REIN reference. A
second complete matched pair is authorized with training seed `20261001`.
Both arms must share that initialization, source schedule and view sequence;
only the CQE objective differs.

The seed-1 pair at `682d2b7` passes its complete saved-evidence audit. Its
no-CQE/CQE mIoUs are `0.6502510456/0.6504147295`, a CQE delta of
`+0.0001636839` (`+0.0164` percentage points). The paired image-bootstrap 95%
interval `[-0.0001642424, 0.0007291625]` crosses zero. Both seed-level point
estimates are positive, but their mean is only `0.0014619189` with sample
standard deviation `0.0018359815`; this is insufficient for a robust
training-seed claim. One prespecified seed-2 pair at seed `20261002` completes
the three-seed protocol. No hyperparameter or checkpoint selection may change.
The final report must give all three deltas, mean/sample standard deviation,
direction count and a training-seed interval; image bootstrap intervals remain
conditional diagnostics and must not be presented as training-seed inference.

Seed-2 at `e00d5f4` also passes audit. Its no-CQE/CQE mIoUs are
`0.6510691679/0.6511041789`, a delta of `+0.0000350110`; its conditional
image-bootstrap interval `[-0.0002584812, 0.0002280830]` crosses zero. Across
all three seeds, the paired delta mean/sample standard deviation is
`0.0009862829/0.0015375639`, all three point estimates are positive, and the
prespecified Student-t 95% interval is `[-0.0028332376, 0.0048058034]`.
The one-sided exact sign-test p-value is `0.125`. Mean no-CQE/CQE mIoUs are
`0.6504825495/0.6514688324`; mean CQE remains `0.0045821651` below the
unmodified REIN baseline. These data provide weak directional evidence but do
not establish statistically resolved or practically meaningful improvement.
No additional long training is authorized; close Phase 16 with a read-only,
hash-pinned aggregation of the three accepted audit artifacts.

The final read-only aggregate passes at
`2e096bdf40d00d3a03f53f9ca2171ffd8c112aa8`. It verifies the three accepted
audit SHA256 values and records mean no-CQE/CQE mIoU
`0.6504825495/0.6514688324`, paired delta mean/sample standard deviation
`0.0009862829/0.0015375639`, Student-t 95% interval
`[-0.0028332376, 0.0048058034]`, and one-sided exact sign-test `p=0.125`.
The aggregate JSON SHA256 is
`43e30e8cbd5165b48210750d0a770f25a87d6ccc9e5755cbf06ae2a4385f3d8c`.
Accordingly, Phase 16 is complete with weak directional evidence but no
statistically resolved or practically meaningful CQE accuracy improvement.
No additional long training is authorized by the current method.
