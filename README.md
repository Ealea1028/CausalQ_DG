# CausalQ-DG

## CausalQ-SCS — GTA5 to Cityscapes complete

All 72 locked checkpoints were [profiled on AutoDL](docs/causalq_scs/p6_acceptance.json).
Across three paired seeds, A4 averages 69.00% and 70.98% Cityscapes mIoU
on DINOv2-L and DINOv3-L. Relative to A0, mean native GTA5 sliding-window
latency increased by 8.41 ms and 4.35 ms respectively. The study used
Cityscapes as its only locked target. Additional domains remain optional.

See the [P6 report](docs/causalq_scs/p6_results.md) and [72-run table](docs/causalq_scs/p6_runs.csv). All 72 runs completed 40k updates each. The [paired CQE results](docs/causalq_scs/ablation_cqe_confirmation_acceptance.json)
cover both backbones and seeds 0–2. CQE minus A4 on Cityscapes is −0.13 pp
on DINOv2-L (95% paired t interval −2.08 to +1.82) and −1.14 pp on DINOv3-L
(−1.78 to −0.50). The raw Anchor effect variance and RMS increase even
as normalized variance falls. A4 remains the prespecified main method.

The eight seed-0 capacity jobs completed 320,000 updates and all selected the
40k checkpoint on the GTA5 holdout. Cityscapes val500 peaks at 69.34% for
DINOv2-L (A4, width 128 and two slots per class) and 71.28% for DINOv3-L
(width 96 and two slots per class) within the capacity matrix. See the
[capacity results](docs/causalq_scs/ablation_capacity_acceptance.json).

The four terminal CausalQ jobs selected 40k on GTA5. Cityscapes results in
same-width and near-budget order are 64.86% / 65.22% on DINOv2-L and
67.39% / 67.92% on DINOv3-L. The [terminal acceptance](docs/causalq_scs/ablation_terminal_acceptance.json)
links the original target evaluation and the recovered source diagnostics.
The four [seed-0 selected VPT results](docs/causalq_scs/ablation_vpt_acceptance.json)
are accepted. The near-budget Cityscapes scores are 66.39% on DINOv2-L and
70.21% on DINOv3-L. Across three paired seeds, A4 exceeds near-budget VPT
by 1.85 and 0.49 Cityscapes percentage points respectively. Both paired
95% intervals include zero. See the
[confirmation results](docs/causalq_scs/ablation_vpt_confirmation_acceptance.json).
The [Stage 4 diagnostics](docs/causalq_scs/mechanisms_acceptance.json) cover
six locked A4 checkpoints and 96 paired image records. Anchor removal
produces a larger mean semantic-score RMS effect than residual removal
on both backbones. The sign of whole-class Value removal's average
semantic CE change differs by backbone. In the
[seed-0 Anchor CQE comparison](docs/causalq_scs/ablation_cqe_acceptance.json),
normalized Anchor-effect variance decreases and absolute variance increases
on both backbones. Cityscapes mIoU decreases by 0.86 and 1.44 percentage
points on DINOv2-L and DINOv3-L respectively. The
[confirmation release](docs/METHOD.md#causalq-scs-stage-5-anchor-cqe) adds
seeds 1 and 2 to the paired comparison.

## Completed — LoRA CausalQ study, Phase39–46

All fourteen LoRA models and the retained DINOv3 U0 L0 have accepted source
and target results. The local audit recomputed 7,500 Cityscapes image records
and validated 7,536 return archive entries. DINOv3 UA L1 reached 66.34%
Cityscapes mIoU. The paired DINOv3 U0 LoRA result improved by 1.31 pp on the
GTA5 holdout and 1.43 pp on Cityscapes. See the
[final report](analysis/lora_causalq_1114/REPORT.md) for all results, effect
and query diagnostics, fixed-final provenance, and the joint PCA summary.

Post-study checkpoint cleanup is accepted. AutoDL retired all 532 reviewed
intermediate payloads, increasing available disk space by 25.046 GiB to
46.595 GiB. The 36 retained LoRA states, including fourteen finals, and
DINOv3 U0 L0 passed the protected-state checks. Local audit matched all 568
cataloged completion-marker hashes. See the
[cleanup acceptance record](experiments/LORA_CAUSALQ_1114/phase46_checkpoint_cleanup_acceptance.json).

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

Experiment plans, project/agent instructions and AutoDL operating handoffs are kept locally and excluded from Git. Source code, configurations, method definitions and experiment evidence remain versioned.

## Completed — Phase43 fresh DINOv2 core LoRA training

The0177006 launch fails before weight loading or any formal update: Phase43
used the shorthand dinov2_vitl14 instead of the accepted/factory identifier
dinov2_vitl14_hpi_p16. The corrected release uses that canonical name and
checks integration-registry membership plus the actual D2 factory route
in a synthetic regression. Preserve the failed zero-step run and D3 finals.
20 focused tests pass (27.22s); real-weight/GPU verification remains AutoDL.

Phase42 is accepted from archive
ad9e3cbcbb94eff994eac9a908c35359e631c4af086c3f9aaccf5b3320212bb7:
four D3 finals40000 each,total160000;156762 new updates plus3238 original.
All final reports/markers/provenance agree,base unchanged,adapters changed,
Patch/CLS intact,no target access. Four-way median24.2859 source images/s is
1.1092 times the same-GPU UA21.8958 baseline,GPU median100%,memory max27.57%.
428/429 four-job-labelled windows pass; the final failed window triggers saved
fallback atCA39945,then its remaining55 updates complete. This is not a claim
that the final short tail obtained another120-second performance measurement.

Only Phase43 is released next: fresh seed0 DINOv2 HPI-p16 U0/UA/C0/CA LoRA,
40000 updates each. Reuse the accepted LoRA/CausalQ/HPI/micro4/effective8 math;
never initialize from a trained D3 or retired L0 head. Hash-pin and preserve
all four D3 finals under their run lock. Measure a new D2 UA formal baseline
on the accepted48GB GPU,then prefer4 jobs with private MPS,actual loader budgets
and saved4->2->1 fallback. All calibration updates count toward the model horizon.
Record D2 Patch/CLS,gradient probes,frozen W0,adapter change and full recovery
states during formal training. No local real weights/data or disposable pilot.
Source diagnostics/PCA wait for45,target evaluation46; do not start44 automatically.

## Completed — Phase42 accepted48GB formal continuation

New-GPU gate archive36e54ac3b781172f2cc4bd18262231427f29850e912a62a0ddafba6ec16a5c16
is accepted: all four state transfers are exact; CA continuous2 versus1+1
recovery has zero model/optimizer difference and exact inputs/RNG. Four probe
updates remain engineering-only and their states never become formal donors.

Continue original U0/UA/C0/CA LoRA states868/753/866/751,total3238,under explicit
new-SHA/runtime provenance in a separate output root. Original payloads and
markers stay byte-exact under the donor lock. No optimizer update,source cursor,
HPI warmup or learning-rate reset occurs during migration. Same-release restart
restores the newest migrated state rather than importing the donor again.

On the accepted RTX4090/50866487296-byte device,measure single-UA speed from
retained formal updates,then prefer4 independent jobs with private MPS and
actual CPU/RAM loader budgets. At12 CPU cores the4-way plan gives2 loaders/job.
Use the same-GPU UA baseline,never the old84GB speed floor. Full states survive
4->2->1 fallback. LoRA/CausalQ math,micro4/effective8,Patch/CLS and40000-step
horizons are unchanged. Remaining156762 updates end this phase; do not launch
Phase43 automatically. Formal48GB parallel performance awaits AutoDL evidence.
Only18 focused local tests passed; no old full-suite rerun or real local weights.

## Archive — Phase42 new48GB GPU recovery gate

Returned audit is accepted: CUDA reports RTX4090,50866487296 memory bytes,
12 CPU cores,BF16 supported. Four cloned checkpoints at868/753/866/751 are
hash-valid (3238 total); original interrupted reports confirm unchanged base
and changed LoRA. The new-instance failure is the old strict GPU identity gate,
before any new optimization. Preserve all donor files and their old identities.

Release only a bounded new-GPU recovery check: validate/load all four states,
then CA two continuous versus1+1 fresh-process updates on temporary copies.
Four engineering updates,zero formal updates; no new-GPU numerical equivalence
with the old GPU is claimed. Software/Python/Torch/CUDA/Transformers/pip remain
locked while the exact audited GPU is explicitly permitted. Return evidence
before formal migration and a new48GB throughput policy. Per user preference,
only necessary focused local tests; no repeated full suite or local DINO loads.

## Archive — Phase42 parallel restart on RTX6000D

User authorizes a fresh parallel restart and preserves the old0277d1e outputs.
U0/UA/C0/CA remain independent seed0/40000-step LoRA models,total160000 updates.
Start up to4 concurrent workers,attempt a private MPS daemon,and budget loaders
from actual CPU affinity/quota,host memory/cgroup limits and shared memory.
Each job keeps micro4/effective8; no head,adapter,optimizer,RNG or adapted features
are shared. All measured optimization steps count as formal training.
One whole-GPU monitor measures aggregate updates/s,activity,wait and memory.
If a120-second formal window fails or CUDA OOM occurs,save full states and retry
at2 then1 concurrent jobs under the same SHA. Compare aggregate speed against
the accepted UA23.6064 source images/s baseline with a5% noise margin.
No extra short-run ranking. Real parallel benefit is not yet GPU-verified.
Per-user testing preference: focused resource/scheduling/MPS tests and syntax
only; do not repeat the old866-test local suite for this orchestration revision.
See local AutoDL handoff for exact-SHA tmux launch and evidence export.

## Archive — Phase42 initial serial release (superseded before restart)

Phase41 requested cleanup is accepted:267 payloads deleted,12183196383 apparent
bytes,zero remaining candidates; D3 U0 final SHA is unchanged. All journal
intents/deletions match the Git allowlist. Observed free space is40543326208 bytes.

Release D3 U0/UA/C0/CA L1 only: four independent fresh seed0 models,40000 steps
each,total160000 updates. Run sequentially inside tmux, each with its own DINO
adapters/head/AdamW state. Preserve original CausalQ/CQE and HPI settings; never
initialize from the trained L0 reference. Reuse accepted micro4/effective batch8,
12 workers and two raw-input slots. No adapted features or gradients are shared.
Save full head/LoRA/optimizer/RNG/source cursor every1000 updates; same-SHA
recovery skips committed work and verified finals. Retain all L1 segments under
a conservative full-history disk budget. Record real formal steady windows;
median<70/p10<60 or other performance failures save and stop for local review.
Next boundary is AutoDL real-weight/source GPU training. Local tests use tiny
synthetic models only. Source mIoU,variance,responsibility and PCA wait for45;
target evaluation waits for46. D2 and B1/B2/B3 LoRA remain subsequent phases.

## Completed — Phase41 L0 retirement; subsequent training is LoRA only

The user cancels further L0 training and confirms all seven U0/UA/C0/CA/B1/B2/B3
variants with LoRA on both DINO backbones:14 fresh models,40000 steps each.
Keep only the accepted D3 U0 L0 final payload and all lightweight evidence.
Returned preview8b43af2 is accepted after archive/member hash checks and exact
comparison of all268 records with the previous accepted inventory. Release only
the reviewed267-file allowlist/12183196383 bytes for CPU-only AutoDL cleanup.
Preserve the byte-exact accepted D3 U0 final and all lightweight evidence.
No formal training or target access is part of this action. Apply revalidates
every candidate under the original locks; return its report before Phase42.
Datasets, pretrained weights and environments remain intact.
See [active scope](experiments/LORA_CAUSALQ_1114/lora_only_scope_20261117.json).
Only D3 U0 retains a paired L0/L1 comparison; the other removed L0 contrasts
become unavailable. Original-backbone PCA still uses pretrained weights directly.

## Archive — Phase41 original baseline continuation (cancelled)

All declared execution candidates have been evaluated. Batch8/combined16 fail
frozen numeric gates; retain their negative results. Baseline GPU median82,
p10 75 passes; select original micro4/head1/accumulation2 execution.
Resume D2 from verified27000 to40000, four heads,52000 remaining updates.
D3 finals stay40000. A new controller verifies checkpoints/source/environment,
then runs the original1af6b2e producer unchanged. No cross-SHA state migration,
new mechanism or cleanup apply. All source/target diagnostics remain later phases.

Implementing LoRA_CausalQ_1114_Plan.md (local-only document), one phase at a time.
Opt-in rank4 Q/V adapters preserve the frozen DINO base and existing CausalQ
objectives; both wrappers now expose CLS separately from Patch/register tokens.
Phase39 returned evidence is accepted: exact initial outputs, both 98304-parameter
adapters, valid gradients, unchanged base weights and native Patch/CLS shapes.
Phase40 recovery at db4ed7f is accepted: both backbones have zero model/optimizer
error, exact input/RNG equality and unchanged base weights. The first failed run
remains archived; its differences are confirmed to be Python/NumPy only.
Phase40 performance at432ab4a is accepted from returned bytes and independently
reduced telemetry: all four L1 UA/B3 workloads select micro4/accumulation2,
two raw-input slots,12 workers; median GPU activity91–97%,p10 88–96%.
Original Phase41 contract: D3/D2 U0/UA/C0/CA L0, eight fresh seed0 heads,
40000 updates each, effective source batch8, BF16 and unchanged HPI optimizer.
Four independent heads share each frozen backbone's no-grad features. L1 never
uses this cache. Immutable1000-update recovery skips already committed updates.
Actual L0 activity is checked in120-second windows; an unmet target saves and
stops for local review. Source mIoU/diagnostics wait forPhase45; target for46.
See exact handoff (local-only document). Phase33–38 remain closed.

## Completed — HPI DINOv2 study, Phase33–38

All seven seed0 models completed 40000 updates each. The seven fixed-final
Cityscapes val500 evaluations are accepted after independent integer confusion
reductions. B5 target mIoU is 62.0539%, +0.1100 percentage points versus U0.
B2 is 62.1193%. All eight predeclared contrasts and negative results appear in
the [final report](analysis/hpi_dinov2_final/REPORT.md). This exploratory single-seed study is complete.

## Archive — Phase37 fixed-final target evaluation

Phase36 B4/B5 are accepted at source mIoU 72.4607% and 72.4340%. All seven heads completed 40000 updates each. Phase37 evaluates the seven frozen finals on Cityscapes val500 at native 1024×2048 with BF16 and shared backbone batch2. See AutoDL handoff (local-only document).

## Archive — Phase36 B4/B5

Phase35 source results are accepted. B1/B2/B3 each completed 40000 updates
and the 2497-image source diagnostics. Source mIoU was 72.4013%, 72.4495% and
72.4771%, respectively. Phase36 trains two fresh seed0 heads, each for 40000
updates, with the frozen v3 execution profile. B4 adds prediction-effect
invariance. B5 also adds the signed positive-contribution margin. Both run
joint source-only diagnostics. See AutoDL handoff (local-only document).

## Archive — Phase35 B1/B2/B3 — 2026-11-05

Phase34 v3 performance evidence accepted. Select double-buffer32 within the5% tie band,12 workers and8-sample packets. Measured gain7.85%, below the10% target. Phase35 runs fresh B1/B2/B3,40000 updates each, then joint source2497 diagnostics. See AutoDL handoff (local-only document).

## Archive — Phase34 v3 performance check — 2026-11-05

Phase34 v2 accepted: U0/UA each40000 updates and2497-image source diagnostics. Source mIoU72.4142/72.3767%; target untouched. One bounded v3 `performance-check` now compares complete execution paths with disposable heads and zero formal updates. No baseline retraining. See AutoDL commands (local-only document).

## Archive — Phase34 throughput plan v3 — 2026-11-05

The plan now requires batched loading with 12 spawn workers, bounded comparison
of larger physical backbone batches, event-driven double buffering and complete
cohort throughput/GPU-activity acceptance. Effective training batch=1 and 40000
updates per model remain fixed by the user's choice. Phase33 evidence is reused;
the v3 execution changes and performance-check action are planned, not released.
The existing Phase34 SHA still denotes its frozen v2 execution. See
plan section5.7 (local-only document)
and current handoff boundary (local-only document).

## Published — Phase34 paired HPI DINOv2 baselines — 2026-11-04

Phase33 accepted:14 exported files and ZIP hash verified; no local weight or
image replay. Freeze physical batch32,12 CPU workers,eager+SDPA and the actual
RTX6000D runtime/weight identities. U0/UA now train fresh seed0/40000 updates
each in one shared-backbone cohort,total80000 updates,1000-step recovery.
Joint five-view source2497 diagnostics reuse original predictions for mIoU.
Only source data is accessed; target evaluation and B1–B5 remain later phases.
See AutoDL handoff (local-only document).

## Archive — Phase33 HPI DINOv2 patch16 preparation — 2026-11-01

Execute the new plan (local-only document) one phase at a time.
Local implementation adds a frozen state-compatible DINOv2-L/16 adapter,
canonical paired input, bounded shared features and independent head recovery.
Only prepare/status/package are released. Next: one AutoDL source-only CUDA
prepare and bounded throughput calibration, zero formal updates and no target
access. Weight/runtime/hardware identities await returned measurements.
See current AutoDL commands (local-only document) and
[implementation map](experiments/HPI_DINOV2_20261031/implementation_map.md).
Historical studies below stay closed; their target scores are not new baselines.

## Completed — 20261020 Diagnostic Plan (Phase28–32) — 2026-10-28

All six new40000-update runs,ten-model source diagnostics and final target
reporting are complete. Phase32 at40c73bc evaluated all six new finals on
frozen Cityscapes500;old U0/C0/CP/CF results are reused.14 returned files and
coverage traces checked;all ten integer confusion matrices independently
reduced. No further AutoDL action or training is pending.
TargetUA/CA=66.0753/66.3220%,+0.8662/+0.6622pp vsU0/C0. UR/CR changes=
+0.2633/-0.1212pp. These are single-seed exploratory point estimates,not
training-seed significance or proof of a unique mechanism. See the
[complete report](analysis/diagnostic_final_report_20261028/REPORT.md),
[performance figures](analysis/diagnostic_final_report_20261028/index.html),
and [source diagnostics](analysis/diagnostic_final_source_20261028/index.html).

## Archive — Phase32 frozen final target evaluation — 2026-10-28 (completed)

Phase31 completed at6943298:six new finals x2497 source images,five views,
zero updates,no target access.14 exported files checked locally. All six
new formal runs are complete:240000 updates total. Ten-model source figures
and per-model/per-class tables are in analysis/diagnostic_final_source_20261028;
see [source analysis](docs/DIAGNOSTIC_PHASE31_RESULTS.md).
Next:evaluate UP/UF/UA/UR/CA/CR on the frozen Cityscapes500,native1024x2048
whole-image BF16. Reuse old U0/C0/CP/CF target results,report all ten and the
predeclared comparisons. No extra training,pilot,model selection or tuning.
AutoDL commands (local-only document).

## Archive — Phase31 final source diagnostics — 2026-10-24（completed2026-10-28）

Phase30 CA/CR completed40000 updates each and2497-image source validation at
61e5d64. Source mIoU=73.8365/73.8411%;deltas vsC0=-0.0177/-0.0130pp.
All six preplanned new runs are complete:240000 updates total. Ten returned
Phase30 files verified;source confusion independently reduced. See
[source results](docs/DIAGNOSTIC_PHASE30_RESULTS.md).
Next:source-only diagnostics of UP/UF/UA/UR/CA/CR final checkpoints,all2497
images per model,identical Phase28 measurements. Reuse U0/C0/CP/CF summaries
and three intervention example groups. Zero new updates,no pilot,ranking
gate,baseline replay or target access. AutoDL commands (local-only document).

## Archive — Phase30 centered matching controls — 2026-10-24

Phase29 UP/UF/UA/UR each completed40000 updates and source2497 validation at
0a0350d. Source mIoU=73.8831/73.7590/73.8529/73.8912%;U0=73.8862%.
18 exported files verified and integer confusion matrices independently
reduced. No new target scores or stability/gain conclusion. See
[source results](docs/DIAGNOSTIC_PHASE29_RESULTS.md).
Next:preplanned CA/CR,each fresh matched seed0/40000 updates,centered queries,
Anchor/Residual consistency weight1;all other recipes match UA/UR. Reuse
1000-step recovery and final-only source validation. No new pilot,ranking
gate,target access or repeated baseline diagnostics. AutoDL commands (local-only document).

## Archive — Phase29 uncentered formal ablations — 2026-10-23

Phase28 returned successfully:four reused final models x2497 source images,
zero updates,no target access.51 exported files verified locally;per-image
raw records remain on AutoDL. See [diagnostic results](docs/DIAGNOSTIC_PHASE28_RESULTS.md).
Phase29 releases UP/UF/UA/UR,each fresh seed0/40000 updates,uncentered residuals,
two-view CE plus exactly one prediction/Full/Anchor/Residual consistency loss.
Reuse the1000-step recovery runner and final-only source validation. No pilot,
raw-stability ranking gate,baseline replay or target access. CA/CR follow in
Phase30 under the original six-run budget. AutoDL commands (local-only document).

## Archive — Phase28 selective-stability baseline diagnostics — 2026-10-20

Execute 20261020_Diagnostic_Plan.md (local-only document) as a new
exploratory study after the old target results were seen. Reuse U0=M0,C0=M1,
CP=P1,CF=M2 final40000 checkpoints;one source-only diagnostic job covers
amplitude/raw+normalized variance,correlation/cancellation,Query/direct-anchor
gradients and responsibility,plus three frozen intervention example groups.
No repeated training,pilot or raw-variance ranking gate. Next phase is formal
UP/UF/UA/UR;this release performs diagnostics only and never reads target data.
See AutoDL handoff (local-only document) and
disk cleanup advice (local-only document).

## Archive — Phase27 complete — final comparison and hypothesis stop — 2026-10-19

All four seed0 models completed40000 updates and final Cityscapes500 evaluation.
Target mIoU: M0=65.2091%,M1=65.6598%,P1=65.7621%,M2=65.8755%.
M2 is +0.2158pp vsM1 on target but -0.1360pp on source; one seed does not
establish a stable gain. The raw anchor-stability prerequisite failed
(ratio27.6012;0/2497 favor anchor),so M3 was not run. No further AutoDL task
or training is pending for this study. Target outcomes do not reopen losses.
See [final report](docs/STRICT_DG_FINAL_REPORT.md),
[tables](analysis/strict_dg_final/comparison.csv) and docs/AUTODL_NEXT.md.

## Archive — Phase26 / frozen final target comparison — 2026-10-18

Formal M1 raw anchor/residual variance ratio=27.6012;0/2497 images favor
anchor. Phase25 completed with zero updates;M3 was NOT started. Plan46/55
therefore stops new losses/M4 and conditional extensions. The existing four
formal seed0 models M0/M1/P1/M2 are complete and frozen at iteration40000.
Next: one final Cityscapes500 evaluation for ALL four,original1024x2048,
no tuning/model selection. Exact checkpoint hashes,recipes and target IDs
are frozen in Git BEFORE target access. No extra GPU smoke/pilot or training.
See docs/AUTODL_NEXT.md. Existing source metrics do not establish DG gains.

## Archive — Phase25 conditional M3 (hypothesis unsupported;M3 not run)

M2 completed40000 updates/source2497:73.71820470% mIoU,delta vsM1=-0.13595782pp.
No source gain or target claim. Next follows plan section46 before M3:
check RAW anchor vs residual variance on the accepted formal M1 iteration40000
checkpoint,all2497 source holdout IDs,fixed appearance seeds. This has not
been measured at the formal state; the old20-step result was unsupported.
One background job checks the trained hypothesis and automatically starts
fresh seed0 M3/40000 updates ONLY if0<raw anchor variance<raw residual variance.
Otherwise stop adding losses and return the negative result. No extra short
smoke,pilot,figures,weight search or target access. See docs/AUTODL_NEXT.md.

## Archive — Phase24 formal M2 release (completed)

P1 completed40000 updates and2497-source validation: mIoU73.84414155%,
delta vsM1=-0.01002097 percentage points. Returned hash-pinned report and
independent confusion reduction accepted; no source gain or target claim.
Next: M2 centered+original Full CQE control, fresh seed0/full40000 updates,
same two-view CE recipe plus normalized Full CQE,lambda1,beta1. No prediction
KL,Anchor-CQE or other new mechanism. Direct formal launch,1000-step recovery,
final-only full source validation. No repeated smoke/pilot/census.
See docs/AUTODL_NEXT.md. Preserve completed M0/M1/P1 outputs.

## Archive — Phase23 formal P1 release (completed)

M0/M1 seed0 each completed40000 updates and2497-image source validation at
2537653. Source mIoU: M0=73.88616267%,M1=73.85416251%,delta=-0.03200015
percentage points. Returned hashes and independent confusion reduction pass;
no target metric or generalization/decomposition improvement claim.
Next: fresh centered P1,40000 updates, same two-view recipe plus valid-pixel
KL(detached original || photometric),lambda1,T1. No extra smoke/pilot or
new census. One background launch with1000-step recovery and final-only
source evaluation. See docs/AUTODL_NEXT.md. M2/M3 remain subsequent phases.

## Archive — Phase22 formal M0-M1 release (completed)

User authorizes proceeding on assumed M1 continuation readiness; this is not
recorded as a measured CUDA pass. No more standalone readiness/pilot/census
gates. Launch fresh seed0 M0 and centered M1 sequentially,40000 updates each,
identical original+photometric CE recipe, fixed-final selection, final-only
full GTA5 source validation. Immutable1000-update recovery checkpoints;
same command resumes interrupted runs. No new CQE loss or target access.
See docs/AUTODL_NEXT.md for the single formal launch and result handoff.

## Archive — Phase21 readiness superseded by user authorization

Priority3 is closed with independent raw CSV/actual-source figure review.
Raw anchor stability is unsupported at the20-step engineering state; no new
Anchor-CQE. Prepare the no-CQE M0/M1 formal baseline comparison by checking
M1 schema2 source-runner continuation in3 fresh processes (8 vs4+4), exactly16
engineering updates, no mIoU/formal training/target access. Same model/recipe,
no new mechanism. See docs/AUTODL_NEXT.md; do not repeat M0 or source census.

## Archive — Phase20 / Priority3

Priority3 complete: returned64 files byte-verified, raw CSVs independently
recomputed, all20 fixed samples visually reviewed. No further transfer or
inference. Raw anchor stability is unsupported at the20-step checkpoint;
no new Anchor-CQE. Next local scope is M0/M1 baseline readiness. Pending
transfer statements below are historical.

Latest: full2497 census report/checksum verified;0/2497 images have lower
raw anchor variance (per-image19-class macro). Analysis archive/actual source
figures are not returned yet. Current action transfers the existing45MiB
ZIP for local raw/visual review, with no new GPU run or loss. Earlier launch
descriptions below are archived. Priority3 is not closed yet.

Current action after accepted gate20 at8500976: full2497 source-holdout census
and systematic20-image/five-class visual audit,4994 forwards and zero updates.
Same20-step engineering checkpoint; no new loss or target access. Raw and
RMS-normalized variance remain separate; no anchor-stability/DG claim from
the bounded gate. See docs/AUTODL_NEXT.md for exact full-census handoff.
Earlier gate20 launch descriptions below are historical.

Gate20 complete report/checksum now accepted; do not repeat it. Next remains
Priority3 full-source census and systematic visual audit, same early M1
checkpoint and zero updates. No raw anchor-stability claim from the sample.

Phase19 component engineering is accepted at 01f59e9 from complete pinned
report/checksum evidence. Current work is read-only responsibility/effect
diagnostics: fixed20 source holdout IDs x original/photo views, same accepted
M1 checkpoint, zero optimizer updates. No model/objective changes or target
access. See docs/QUERY_COMPONENT_DIAGNOSTICS.md and docs/AUTODL_NEXT.md.
Full-holdout scientific analysis and formal ablations remain later work.

## Archive — Phase19 / Priority2

Complete returned report/checksum bytes are now accepted with all16 rows,
exact source CE replay and unchanged model/RNG/files. Priority2 is complete;
no more inference/export is needed. Earlier pending statements are archived.

Latest f5ca5b5 terminal tails report exit0, CE error0 and unchanged model/RNG/
files. Full report/checksum acceptance remains pending. Current action in
AUTODL_NEXT.md exports existing evidence only; do not repeat inference.
The next-launch wording below is historical until that audit completes.

The `CausalQ_DG_1016.txt` Priority0 source-development engineering is accepted.
The complete 500-update pilot report/checksum is pinned and audited; source
mIoU 35.7242% remains a diagnostic, not formal M0. No repeats of that pilot.

Priority1 centered-query engineering is accepted from the complete 9583925
report: algebra errors below 8e-9, zero gradient-sum/alpha-zero/prediction
roundtrip error and peak reserved 1.417969 GiB. No M1 mIoU or formal result.
Priority2 now adds opt-in anchor-only components to the same model/head,
sharing one backbone pass per view. Full/anchor effects retain the pre-addition
logit contract; residual contribution is their FP32 difference, not an
independent residual causal effect. Default forward and legacy APIs stay fixed.
Next AutoDL gate loads the SAME immutable M1 checkpoint and checks eight
source images under original/photometric views, with zero optimizer updates.
No new loss, formal training, target access or effect-stability claim. Final
target evaluation remains blocked until architecture and weights freeze.
Old launchers read Cityscapes during development
and must not be used for new M0–M4/P1 experiments. Static R=2's 65.2849% remains
a historical reference. Phase 16 remains closed.
The historical status and working-directory narrative below is retained for
provenance; the active action is exclusively `docs/AUTODL_NEXT.md` (local-only document).

Counterfactual Query Effect Distillation for domain-generalized semantic segmentation.

The project studies whether the prediction effect of class-specific semantic queries can remain stable under appearance-only interventions. The first implementation target is a frozen DINOv3 ViT-L/16 backbone with a lightweight segmentation head and a grouped causal-query residual branch.

## Current status

The A0--A5 core sequence and Phase 11--16 studies are complete. Static R=2 remains the supported DINOv3 model (`0.652849 ± 0.015138` final Cityscapes mIoU over three seeds). Phase 14's learned-null variant improves seed-0 segmentation but worsens effect localization, so it remains a negative ablation. The §41 GTA5 → Cityscapes figures are qualitative diagnostics only. The completed §42 backbone comparison finds ViT-L above ViT-B in mIoU (`0.652849` versus `0.563878` mean) and below it in normalized cross-style effect variance (`0.000567443` versus `0.000961160` mean) for all three paired seeds. Phase 16's REIN transfer gives a three-seed matched CQE gain of only `+0.0986 ± 0.1538` percentage points; its training-seed 95% interval crosses zero and mean CQE mIoU remains below the unmodified REIN reference. This is weak directional evidence, not a statistically resolved or practically meaningful CQE improvement. Other target datasets remain deferred. See `experiments/REIN_PHASE16_RUNTIME/report.md` and `docs/AUTODL_NEXT.md`.

## Working directories

Phase 16's pinned REIN runtime now passes CUDA NMS and xformers attention.
The backbone and full Mask2Former synthetic forward/backward gates also pass.
The 20 source-data optimizer updates returned finite losses and exit 0.
The complete report passes target inference, frozen-weight, normalization and
memory audit (3.881 GiB peak reserved). Pinned protocol inventory exits 0.
Adapted GTA5/Cityscapes data pipelines now pass the operator's gate at b645793.
The 80-microbatch / 20-update accumulated PolyLR gate passes at 3ca6731,
including exact compact checkpoint restoration (3.920 GiB peak reserved).
Five-image original-resolution slide evaluation exits 0 at 59d522b; its low
20-update diagnostic scores are not accuracy acceptance. The 500-update pilot
exits 0 at b4e292d and passes saved-evidence audit at 3601ecd (50-image
diagnostic mIoU 0.235189, checkpoint roundtrip 0, peak reserved 4.217 GiB).
Cache inventory finds no useful data-volume cache savings. Next verify bounded
checkpoint continuation including RNG and source sampler before the formal baseline.
The a10c1f6 continuation attempt failed optimizer-state comparison; checkpoint
loading now preserves its input dictionaries and checks full restoration before replay.
The corrected same-process gate passes at 5fee730 (parameter error 1.28e-7).
Independent-process restore replay passes at 1671f1a (parameter error 1.79e-7).
The source runner integration and saved-evidence audit pass. The first formal
attempt was correctly excluded after a project-side PolyLR guard error; the
guard now matches MMEngine's 39,999-step internal horizon. The corrected
`d6fc52c` seed-0 run and its saved-evidence audit at `1da98b5` are accepted:
40,000 optimizer updates, 160,000 microbatches and fixed-final Cityscapes mIoU
`0.656051`. This is the REIN source-only reference, not a CQE result. The
class-specific residual branch over frozen REIN semantic logits passes its
80-microbatch / 20-update no-CQE smoke at `14d3e5a`: finite optimization,
nonzero branch gradients, exact class isolation and unchanged base parameters.
Native Mask2Former queries are not relabelled. The smoke's saved files pass an
independent read-only audit at `161f077`. Next is a matched 20-update smoke
that compares the same branch and photometric views with and without CQE.
Its first attempt stopped before updates on compact-checkpoint coverage; the
retry activates and verifies REIN's trainability hook before restoration.
The matched no-CQE/CQE 20-update smoke completed at `3644785`; its saved-file
first audit at `fa9c492` rejected objective reconstruction because its Python
float64 sum did not reproduce the producer's float32 tensor addition. The
audit now models float32 rounding and has a focused regression test. The v2
audit passes at `f18c2c2`; it verifies evidence integrity but provides no
target accuracy result. The user-approved formal seed-0 pair was implemented;
its first launch at `8c1396c` failed before initialization because its file-path
entry point could not import `tools`. No training occurred. The launcher now
uses module entry points with an import preflight; the paired protocol remained
unchanged and the repaired launch described below superseded that failure.
That launch completed at `8640215`, with a preliminary CQE-minus-control gain
of `+0.2760` mIoU points. Its first saved audit exposed an auditor-only
accumulation-boundary indexing error; seed-0 training must not be repeated.
The immediate next gate is a corrected read-only audit of the immutable run.
That corrected audit passes at `96b193d`: the seed-0 CQE gain is `+0.2760`
points and its paired image-bootstrap 95% interval is `[+0.2119, +0.3437]`
points. This is conditional on one training seed and remains below the original
REIN reference. Seed-1 then passes its full audit at `682d2b7`: CQE is again
positive versus its matched control, but only by `+0.0164` points and its
conditional image bootstrap interval crosses zero. Across seeds 0--1 the paired gain is
`0.1462 +/- 0.1836` points (mean +/- sample standard deviation). A fixed
seed-2 matched pair therefore completed the final planned training-seed
replicate used to decide the CQE performance claim.
Seed-2 passes at `e00d5f4` with another positive but negligible `+0.0035`
point delta and an image-bootstrap interval crossing zero. Across all three
seeds CQE gains `+0.0986 +/- 0.1538` points, with a training-seed t interval
that crosses zero; all CQE variants remain below the original REIN reference.
The hash-pinned aggregate passes at `2e096bd`, records the bounded conclusion,
and sets `no_additional_long_training_authorized: true`. Phase 16 is closed;
the current plan contains no further authorized AutoDL experiment.
See `experiments/REIN_PHASE16_RUNTIME/report.md` for the
feasibility assessment and `docs/AUTODL_NEXT.md` for the fixed remote boundary.

- Local development: this repository
- AutoDL project: `/root/autodl-tmp/CausalQ_DG`
- AutoDL datasets: `/root/autodl-tmp/datasets`
- AutoDL pretrained weights: `/root/autodl-tmp/pretrained`
- AutoDL outputs: `/root/autodl-tmp/outputs/CausalQ_DG`

## Local verification

```bash
python -m pytest
```

Local verification is CPU-only. Do not use a local GPU for formal DINOv3-L training.

## Project phases

1. Repository scaffold and contracts
2. AutoDL environment verification
3. Dataset inspection and conversion
4. DINOv3 backbone smoke test
5. Source-only baseline
6. Query-only model
7. Style intervention
8. Prediction-consistency control
9. CQE training
10. Query diversity
11. Style ablation
12. Query-count ablation
13. Query-interaction ablation
14. Learned-null intervention baseline
15. DINOv3-B scaling control (GTA5 → Cityscapes only)
16. DINOv2-L/REIN transfer feasibility (in progress; GTA5 → Cityscapes only)

See `CausalQ_DG_Project_Plan.md` for the complete specification and `docs/AUTODL_NEXT.md` for the next remote action.
