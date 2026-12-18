# CausalQ-SCS 研究结果与 P6 推理成本测量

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
- 同宽 VPT 和近预算 VPT 分别在所选层临时插入 38 个提示。A4、A3 和近预算 VPT 的适配参数分别为 1,194,240、1,128,448 和 1,189,440。解码器含可训练查询共 20,605,396。总表按配置及模块计算，P6 另从加载后的模型逐项计数。
- 冻结 DINOv2-L/14 转 p16 和 DINOv3-L/16。保持 Patch、CLS、register 与第 8、12、16、24 层 REIN taps。[P3 实测](p3_acceptance.json)覆盖 512×512、512×640、两步更新、冻结和重载。训练为 GTA5 22,469 张，验证 2,497 张，源 batch 4，每张含原图及风格配对。AdamW 学习率 1e−4，Poly 指数 0.9，衰减 0.05，归一化、指定 embedding 和 Query 免衰减。预热和选层搜索均为零。
- Cityscapes val500 是唯一锁定目标，跨目标均值与最差目标数值均等于该列。历史已观察此域。BDD100K 和 Mapillary 尚无本轮预注册与可用性证据，未测。目标域未用于选点。所有评估单尺度，无 TTA。
- 训练速度取每个作业日志的源图吞吐中位数，单步毫秒估算为 4000 除以该吞吐。确认轮 A0/A4 缺少汇总字段，使用已验收训练包中 step ≥ 100 的日志。显存为各进程峰值保留量。各批次串并行调度不同，不能用这些速度代替独占推理延迟。

## P6 唯一待测项

新增 tools/scs_results.py 合并已验收清单，tools/profile_scs_p6.py 复用 make_models 和 slide_predictions，scripts/run_scs_p6.sh 负责实例锁、清理预览和回传。训练接口、权重和选点规则保持原样。

AutoDL 在固定提交下运行 `bash scripts/run_scs_p6.sh "$(git rev-parse HEAD)" profile`。逐个加载已选模型，源域固定前 16 个样本提前放到 GPU。单图 512 中心裁剪和原尺寸滑窗分别预热 5 次，逐图同步计时到 argmax，输出每图毫秒、中位数、峰值分配与保留显存。滑窗 512、步长 341、tile batch 4，BF16 骨干和 FP32 head。计时排除读取和主机传输，显存包含常驻输入。零更新，零目标域推理。权重缺失单列，不能替换为其他步数。相同提交可续测。

回传后合并成本列，完成主协议。仅在取得额外目标域且预先冻结标签映射、样本清单和比较组后，考虑用现有 A0、A3、A4 权重扩展外部验证。

## 本机验证

在 PowerShell 使用仓库虚拟环境执行，Bash 语法检查通过。

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
.venv/Scripts/python.exe -m pytest -q -rs --tb=short --basetemp outputs/p6-8af2
& 'D:/Git/Git/bin/bash.exe' -n scripts/run_scs_p6.sh
```

原始测试摘要为 `1030 passed, 4 skipped, 14 warnings in 201.54s (0:03:21)`。两项跳过涉及 Windows 非特权符号链接，另两项需要本机未安装的 transformers。警告来自 matplotlib 的 Pyparsing 弃用接口。GPU 延迟及实测参数计数等待实例回传。
