# CausalQ-SCS 双骨干实验结项报告

**主协议已完成。** 72 次训练全部完成源域选点、Cityscapes 评估和 P6 推理测量。A4 对比 A0，DINOv2 和 DINOv3 的目标域 mIoU 分别增加 2.41 和 2.31 个百分点，GTA5 原图推理耗时分别增加 2.96% 和 1.38%。DINOv2 的配对差区间跨零。主配置保留 A4，不将 CQE 纳入默认训练。

## 主结果

[72 个作业总表](p6_runs.csv)包含两条骨干各 26 个 seed 0 配置，以及 A0、A3、A4、近预算 VPT、E_cqe 的 seed 1 和 2。共 2,880,000 次正式更新。每行的 evidence 对应同目录同名 JSON，可按 run 检索检查点、训练身份、两域 19×19 混淆矩阵和逐层诊断。A0/A4 的源域矩阵分别见 [seed 0](p5_source_selection.json) 和 [seed 1、2](confirmation_acceptance.json)。

下表为种子 0、1、2 的 mIoU 百分数，报告均值 ± 样本标准差。每次训练在 10k、20k、30k、40k 候选中按 GTA5 留出集最高 mIoU 选点，同分取较早步。每域累计有效像素混淆矩阵后对 19 类等权平均，忽略标签 255。

| 方法 | DINOv2 GTA5 | DINOv2 Cityscapes | DINOv3 GTA5 | DINOv3 Cityscapes |
|---|---:|---:|---:|---:|
| A0 冻结骨干 | 81.77 ± 0.66 | 66.59 ± 1.32 | 83.26 ± 0.39 | 68.67 ± 0.70 |
| A3 静态 Write | 82.94 ± 0.50 | 68.40 ± 0.75 | 84.18 ± 0.29 | 71.28 ± 1.05 |
| A4 主配置 | 82.61 ± 0.30 | 69.00 ± 0.33 | 84.11 ± 0.29 | 70.98 ± 0.32 |
| 近预算 VPT | 81.92 ± 0.33 | 67.15 ± 0.90 | 83.47 ± 0.19 | 70.49 ± 0.27 |
| A4 + Anchor CQE | 82.38 ± 0.54 | 68.87 ± 0.46 | 84.30 ± 0.14 | 69.84 ± 0.45 |

| Cityscapes 配对差，百分点 | DINOv2 均值 [95% CI] | DINOv3 均值 [95% CI] |
|---|---:|---:|
| A4 − A0 | +2.41 [−1.59, +6.42] | +2.31 [+0.88, +3.74] |
| A4 − A3 | +0.59 [−1.69, +2.87] | −0.30 [−2.23, +1.62] |
| A4 − 近预算 VPT | +1.85 [−0.78, +4.48] | +0.49 [−0.70, +1.68] |
| E_cqe − A4 | −0.13 [−2.08, +1.82] | −1.14 [−1.78, −0.50] |

区间按三个同种子差值的双侧 t 区间计算，自由度 2，无多重比较校正。DINOv3 上 A4 相对 A0 有正向证据。A4 相对 A3 和近预算 VPT 的区间均跨零，两条线都尚不能确认图像条件化 Read 的独立增益。A4 维持预设主配置。DINOv3 三个种子加入 CQE 后分别下降 1.44、0.98、1.00 个百分点。DINOv2 对应变化为 −0.86、+0.70、−0.22，方向不一致。[CQE 复验](ablation_cqe_confirmation_acceptance.json)包含逐种子数据。

![双骨干配对差值与区间](p6_paired.png)

**逐类表现。** A4 相对 A0 的 Cityscapes 类别 IoU 变化分布不均。DINOv2 的火车和卡车分别增加 19.52 和 5.76 个百分点，DINOv3 的人行道和火车分别增加 13.42 和 9.61。两线的交通灯分别增加 2.31 和 2.41，自行车分别下降 1.35 和 1.40。这里按各 seed 的全域混淆矩阵计算类别 IoU 后求配对差均值，仅用于描述。

## 方差与 Query 责任

用 128 张源域图各自的原图和四种固定光度视图统计记忆，先按图像、再按类和层等权汇总。下表取三种子均值。正确类质量使用原图上 GT 区域的 Write 类质量，各类在存在时按图平均，再等权平均类别和层。A0 没有槽，相关字段留空。A1 和 VPT 的责任分别来自末端读出和上下文化提示的余弦 softmax，表内单列算子。

| 骨干 | 方法 | 记忆 Var_A | 记忆 Var_R | 原图正确类质量 | Anchor 效应原始方差 | 效应 RMS | 效应归一化方差 |
|---|---|---:|---:|---:|---:|---:|---:|
| DINOv2 | A4 | 2.060e−3 | 2.393e−4 | 5.54% | 3.045e−7 | 6.749e−4 | 0.3463 |
| DINOv2 | E_cqe | 1.347e−3 | 1.674e−4 | 6.12% | 1.349e−5 | 1.767e−2 | 0.0236 |
| DINOv3 | A4 | 1.344e−3 | 1.462e−4 | 5.25% | 1.970e−8 | 1.164e−4 | 0.4702 |
| DINOv3 | E_cqe | 6.124e−4 | 8.624e−5 | 6.39% | 2.013e−6 | 8.474e−3 | 0.0207 |

预测效应来自同一清单前 16 张图的末层 Anchor Value 干预，固定 Key 和 softmax 分母。加入 CQE 后，记忆方差下降，预测效应的原始方差与 RMS 同时升高。归一化方差随分母增长而下降，不能据此推断目标域改善。逐图干预限于模型内部路径。[A4 机制记录](mechanisms_acceptance.json)另提供层关闭、类别和 residual 移除及梯度分解。

逐层数据位于各验收文件的 jobs → run → source_diagnostics → layer_means，首轮 A4 使用 diagnostics。memory_anchor、memory_residual 的三行依次为原始方差、RMS、归一化方差。class_mass、slot_mass、gt_class_mass、gt_slot_mass、gt_conditional、gt_auxiliary 按原图及四种风格排列，gt_slot_switch 按四个风格相对原图排列。gt_observation_images 按类别记录有效图数。

## 覆盖和限制

- A1 与近预算 A1 使用受控末端读出，A2 仅第 24 层，A5 关闭辅助监督。S0–S2、位置、层数、匹配预算及容量组仅有 seed 0。固定宽度 J=1 和 J=4 分别复用 A2 和 A4。容量组改变一项宽度或槽数，未展开全因子实验。
- 同宽 VPT 和近预算 VPT 分别在所选层临时插入 38 个提示。A4、A3 和近预算 VPT 的适配参数分别为 1,194,240、1,128,448 和 1,189,440。解码器含可训练查询共 20,605,396。P6 从加载后的 72 个模型逐项计数，均与原表一致。A4 合计 21,799,636 个可训练参数。
- 冻结 DINOv2-L/14 转 p16 和 DINOv3-L/16。保持 Patch、CLS、register 与第 8、12、16、24 层 REIN taps。[P3 实测](p3_acceptance.json)覆盖 512×512、512×640、两步更新、冻结和重载。训练为 GTA5 22,469 张，验证 2,497 张，源 batch 4，每张含原图及风格配对。AdamW 学习率 1e−4，Poly 指数 0.9，衰减 0.05，归一化、指定 embedding 和 Query 免衰减。预热和选层搜索均为零。
- Cityscapes val500 是唯一锁定目标，跨目标均值与最差目标数值均等于该列。历史已观察此域。BDD100K 和 Mapillary 尚无本轮预注册与可用性证据，未测。目标域未用于选点。所有评估单尺度，无 TTA。
- 训练速度取每个作业日志的源图吞吐中位数，单步毫秒估算为 4000 除以该吞吐。确认轮 A0/A4 缺少汇总字段，使用已验收训练包中 step ≥ 100 的日志。显存为各进程峰值保留量。各批次串并行调度不同，不能用这些速度代替独占推理延迟。

## P6 推理成本

[实测记录](p6_acceptance.json)与[逐作业结果](p6_runs.csv)通过 run 和 checkpoint SHA256 关联。全部 72 份选中权重均匹配，30k 共 5 份，40k 共 67 份。使用 GTA5 源域诊断清单前 16 张图。每个作业的 512×512 中心裁剪和原图 1052×1914 滑窗分别预热 5 次、各计时 16 次，共 2,304 个有效观测。单图同步计时到 argmax，排除载入和主机传输。滑窗步长 341，每批 4 个窗口。下表对每个 seed 的 16 次计时取中位数后，在三个 seed 间等权平均。显存为三个种子各自峰值的均值，包含预载输入。

| 骨干 | 结构 | 512 耗时 ms | 原图耗时 ms | 原图峰值分配 GiB | 原图峰值保留 GiB |
|---|---|---:|---:|---:|---:|
| DINOv2 | A0 | 24.77 | 283.89 | 3.380 | 4.051 |
| DINOv2 | A3 | 25.00 | 288.48 | 3.385 | 4.059 |
| DINOv2 | A4 | 25.19 | 292.30 | 3.385 | 4.061 |
| DINOv2 | 近预算 VPT | 24.77 | 288.01 | 3.387 | 4.055 |
| DINOv2 | A4 + CQE | 25.23 | 290.27 | 3.385 | 4.061 |
| DINOv3 | A0 | 27.17 | 314.70 | 3.376 | 4.045 |
| DINOv3 | A3 | 27.59 | 318.91 | 3.381 | 4.049 |
| DINOv3 | A4 | 27.70 | 319.05 | 3.381 | 4.049 |
| DINOv3 | 近预算 VPT | 27.36 | 316.54 | 3.383 | 4.047 |
| DINOv3 | A4 + CQE | 27.84 | 321.24 | 3.381 | 4.049 |

两线的 A4 比 A0 分别多用 8.41 和 4.35 ms 完成原图推理。A4 与 E_cqe 共用推理结构，CQE 仅在训练中参与计算，细微计时差异不能解释为模型加速。此处测量的是固定源域图像上的推理成本，不能直接外推到 Cityscapes 的线上端到端速度。

设备为 AutoDL NVIDIA GeForce RTX 4090，驱动 595.71.05，Python 3.12.16、PyTorch 2.7.0+cu128、CUDA 12.8、Transformers 4.56.1、MMCV 2.1.0、MMEngine 0.10.7、MMDetection 3.3.0、MMSegmentation 1.2.2。REIN 固定 dc063429c4dadc0da9c6252b3db22fc55a9882ab。BF16 骨干、FP32 head。此次增加 0 次优化器更新，未使用目标数据。

## 26 组配置的同种子对照

以下全部使用 seed 0，避免把单次结果与三种子均值混在同一表中。D2、D3 分别为 DINOv2-L 和 DINOv3-L。GTA5 与 Cityscapes 列为 mIoU 百分数，耗时为源域原图推理中位数。每个配置的具体层集合、槽数和共享方式见验收 JSON 的 identity.recipe。

| 配置 | 适配参数 | D2 GTA5 | D2 City | D2 ms | D3 GTA5 | D3 City | D3 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | 0 | 81.17 | 65.07 | 283.21 | 82.81 | 67.95 | 313.58 |
| A1 | 369,409 | 82.74 | 64.86 | 288.70 | 83.05 | 67.39 | 320.02 |
| A1_budget | 1,197,569 | 82.51 | 65.22 | 288.95 | 83.19 | 67.92 | 319.34 |
| A2 | 400,896 | 82.39 | 68.09 | 286.36 | 83.16 | 69.81 | 318.03 |
| A3 | 1,128,448 | 83.38 | 67.76 | 288.79 | 84.42 | 71.66 | 320.55 |
| A4 | 1,194,240 | 82.93 | 69.34 | 291.40 | 83.96 | 70.92 | 319.27 |
| A5 | 1,194,240 | 82.52 | 66.75 | 291.89 | 84.27 | 70.88 | 319.78 |
| C_vpt | 543,744 | 82.97 | 64.86 | 286.98 | 83.29 | 68.69 | 318.68 |
| C_vpt_budget | 1,189,440 | 82.11 | 66.39 | 288.92 | 83.68 | 70.21 | 316.44 |
| S0 | 1,208,832 | 82.70 | 69.67 | 289.94 | 84.66 | 71.64 | 320.83 |
| S1 | 1,194,240 | 82.21 | 69.37 | 290.07 | 84.64 | 71.65 | 322.69 |
| S2 | 1,587,456 | 82.91 | 67.71 | 289.72 | 84.17 | 71.76 | 320.00 |
| L_shallow | 1,194,240 | 83.31 | 67.98 | 294.33 | 84.00 | 70.21 | 319.09 |
| L_uniform | 1,194,240 | 83.34 | 68.32 | 290.12 | 84.23 | 69.26 | 317.93 |
| L_late | 1,194,240 | 82.61 | 68.62 | 292.31 | 84.20 | 70.54 | 318.10 |
| L_j2 | 665,344 | 82.30 | 67.35 | 290.02 | 83.88 | 69.99 | 315.98 |
| L_j6 | 1,723,136 | 83.64 | 68.05 | 296.13 | 85.00 | 70.98 | 321.60 |
| L_j24 | 6,483,200 | 84.18 | 68.11 | 312.33 | 83.96 | 71.82 | 341.77 |
| L_b1 | 1,188,848 | 81.82 | 66.14 | 290.24 | 82.60 | 68.73 | 319.08 |
| L_b2 | 1,181,992 | 82.84 | 67.01 | 289.44 | 83.52 | 69.42 | 319.95 |
| L_b6 | 1,160,336 | 82.43 | 67.79 | 293.19 | 84.53 | 70.60 | 320.67 |
| P_d64 | 568,448 | 82.24 | 67.74 | 289.95 | 84.22 | 69.36 | 317.87 |
| P_d96 | 873,152 | 82.94 | 67.06 | 289.13 | 83.84 | 71.28 | 319.33 |
| P_r1 | 1,191,808 | 82.25 | 66.70 | 289.89 | 83.97 | 70.15 | 320.92 |
| P_r4 | 1,199,104 | 83.35 | 69.21 | 290.02 | 84.76 | 69.80 | 320.40 |
| E_cqe | 1,194,240 | 82.35 | 68.48 | 289.97 | 84.14 | 69.49 | 320.53 |

**单种子观察。** DINOv3 的全层 L_j24 达到 71.82%，其适配参数约为 A4 的 5.43 倍。近预算层数对照中，两线的 J=4 均高于 J=1、2、6。DINOv2 的 S0 与 DINOv3 的 S2 分别达到 69.67% 和 71.76%，但共享方式的收益方向随骨干变化。上述对照没有用于事后更改主配置。

## 实现与复现

- [接入审计](project_audit.md)列出模型和数据入口。causalq/models/scs.py 与 scs_segmentor.py 提供共享 Query、按层 Read/Write、辅助监督和可关闭注入。主配置层为 12、16、20、24，宽度 128、每类 2 槽、4 头，最后注入层辅助损失权重 0.1。SCSBackbone.forward 返回特征对象和可选辅助输出，特征对象同时保留 Patch、CLS、register 及多尺度抽取所需的中间层。原有骨干接口保留。
- causalq/runtime/scs_training.py 与 tools/train_scs_p4.py 管理参数分组、冻结骨干和紧凑 checkpoint。scs_diagnostics.py 与 scs_cqe.py 分别处理诊断及独立 CQE 扩展。scs_terminal.py 和 scs_vpt.py 为受控比较入口。
- tools/scs_results.py 关联源域锁定权重。tools/profile_scs_p6.py 复用 make_models 和 slide_predictions。tools/accept_scs_p6.py 在本机合并计时、显存及参数量，不加载真实模型。下表为历史 AutoDL 运行记录，均已执行，无需重跑。各行需使用对应提交的独立检出目录，不能把旧命令直接套用在最新提交上。

| 任务 | 原提交下的命令 |
|---|---|
| 首轮训练 | `bash scripts/run_scs_p4.sh 26700d089e1cda17c81396630ca9122e590ef2d4` |
| 源域选点 | `bash scripts/run_scs_p5_source.sh 1180f17589813736c93f541a65ac24082989efa1` |
| 锁定评估 | `bash scripts/run_scs_p5_selected.sh 099cfc155247169b451d8daa4524d162eb24254f` |
| A0/A4 复验 | `bash scripts/run_scs_confirmation.sh 4b1a8b13fc7171df1837536bdfffdb7e146a3b1a` |
| 复验评估 | `bash scripts/run_scs_confirmation_eval.sh 202390e5b2174f63ba69d873136a03a6c5f17293` |
| a2_a5 | `bash scripts/run_scs_ablation.sh 66c608ec026cc0e2e2f9bdba024ea73f80b47bfb ablation_a2_a5` |
| a3 | `bash scripts/run_scs_ablation.sh 4ba6691323017075b5283e1818583176905eed2d ablation_a3` |
| a3_confirmation | `bash scripts/run_scs_ablation.sh 623058965f4029e1afe67fb50ecdde7c1640edd0 ablation_a3_confirmation` |
| s0_s1 | `bash scripts/run_scs_ablation.sh dceba6127576c1ef5f1c88e9f342b8484a4f3762 ablation_s0_s1` |
| s2 | `bash scripts/run_scs_ablation.sh 88b047c67c2b71c8af5cf772eadd15c18962dfb3 ablation_s2` |
| positions | `bash scripts/run_scs_ablation.sh 63a998666fcf2a07f236a4008e0801e7d2d7e35d ablation_positions` |
| layer_counts | `bash scripts/run_scs_ablation.sh 6d9c737476d62520729cd9a1ede48ab2d2fb9bad ablation_layer_counts` |
| matched_budget | `bash scripts/run_scs_ablation.sh 7c7831753adb4ab5b28246fe7457bea45b79259e ablation_matched_budget` |
| capacity | `bash scripts/run_scs_ablation.sh 48cac14b42cdf0af89d9095f49c91e303c53c644 ablation_capacity` |
| terminal | `bash scripts/run_scs_ablation.sh dadcd6ae373819deb212385c0699eb62f7d5d140 ablation_terminal` |
| 末端诊断恢复 | `bash scripts/run_scs_ablation.sh 79cf138b4c06875c62e0fcbf982187219d4350c8 ablation_terminal --recover-terminal-diagnostics` |
| vpt | `bash scripts/run_scs_ablation.sh 66fad919d356f7844550437a116fb1df330ba78e ablation_vpt` |
| vpt_confirmation | `bash scripts/run_scs_ablation.sh 183286c3712e5dae55d380289e6634a72730f12a ablation_vpt_confirmation` |
| A4 机制 | `bash scripts/run_scs_mechanisms.sh 76c56828af99b4f2184ffd85abae0573ace91eb1` |
| cqe | `bash scripts/run_scs_ablation.sh d81a92811fb1cf63a72cef602b19e6c6a872b9b2 ablation_cqe` |
| cqe_confirmation | `bash scripts/run_scs_ablation.sh 8697d1329dfd7b53214f14d908265e74ad7164b9 ablation_cqe_confirmation` |
| 推理成本 | `bash scripts/run_scs_p6.sh ee240c295ffbd2dec9729a6fada0a1a507f15f74 profile` |

## 结项与后续边界

GTA5 → Cityscapes 主协议已完成。A4 提升了两线目标域均值，对 A3 的差异仍然不确定。下一步若取得 BDD100K 或 Mapillary 的数据授权、可用数据与预注册协议，可优先复用 A0、A3、A4 现有权重进行外部评估。若研究重点转向 Read 的独立贡献，可先预注册 A3、A4 的新配对种子 3、4。上述两项均为可选扩展，未启动。

## 本机验证

在仓库根目录下的 PowerShell 执行。验收命令使用本机回传文件，不需 GPU。

```powershell
.venv/Scripts/python.exe -m tools.accept_scs_p6 CausalQ_SCS/p6
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
.venv/Scripts/python.exe -m pytest -q -rs --tb=short --basetemp outputs/p6-f68a
```

回传验收输出为 `Accepted 72 locked runs, 16 images per mode`。

本机全量结果为 `1032 passed, 4 skipped, 14 warnings in 194.37s (0:03:14)`。两项因 Windows 缺少非特权符号链接权限而跳过，两项因本机缺少 transformers 而跳过。警告来自 matplotlib 使用已弃用的 Pyparsing 接口。GPU 运行证据见 P3 和 P6 记录。
