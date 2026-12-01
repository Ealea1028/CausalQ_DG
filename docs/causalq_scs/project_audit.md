# CausalQ-SCS P0 双线接入审计

| 用途 | 当前项目入口 | SCS 接入点 |
|---|---|---|
| DINOv2-L/p16 | causalq/models/dinov2_wrapper.py、tools/convert_dinov2_for_rein.py | 保留转换后的 REIN 权重和原生位置插值。SCS 配置显式使用零基 taps [7,11,15,23]，现有 HPI 包装器默认 [5,11,17,23]。 |
| DINOv3-L/p16 | causalq/models/dinov3_wrapper.py、causalq/models/backbone_factory.py | 同一次 forward 已返回 Patch、CLS 和 register。SCS 从逻辑 [8,12,16,24] 个 block 的归一化前输出取 tap，保留原生 RoPE、末层 norm 和特殊 token。 |
| REIN | scripts/run_rein_g2c.sh、tools/prepare_rein_g2c.py、tools/check_rein_segmentor.py | 复用固定提交的 Mask2Former 和特征金字塔。受控组使用独立的 100×256 解码 embedding。 |
| 数据 | manifests/gta5_source_split.json、manifests/cityscapes_val500.txt、scripts/run_lora_phase45_source.sh、scripts/run_lora_phase46_target.sh | 复用 GTA5 划分和 Cityscapes val500，沿用 REIN 的输入和 slide 评估设置。 |

最小实现顺序为共享 Query 与 Read–Write 核心及梯度测试，两种宿主注入与共同 Mask2Former 训练入口，双线 A0/A4 配置以及源域和锁定目标评估。首轮采用 GTA5、Cityscapes、19 类、ignore 255、p16、40,000 optimizer updates 和每步四张源图。

## AutoDL 接入条件

此前 DINOv3 在 causalq-lora1114 环境运行，原版 REIN 在单独的 OpenMMLab 环境运行。SCS 接入需要 REIN head 的 GPU backward 在同一进程内将梯度传回 SCS。

首次探测在 CausalQ 提交 `47cab11ab713a8acc52897befbe6aae84ed30ee9` 和 REIN 提交 `dc063429c4dadc0da9c6252b3db22fc55a9882ab` 执行。AutoDL 回传 Python 3.12.16、Torch 2.7.0+cu128、Transformers 4.56.1、RTX 4090（50,866,487,296 bytes）。DINOv3ViTModel 导入成功。随后在 `rein_import` 报 `ModuleNotFoundError: No module named 'mmcv'`，退出码 1，优化更新数为 0。

用 `scripts/setup_scs_rein_autodl.sh` 克隆该 DINOv3 环境，在克隆环境里按原 REIN 版本固定 MMCV 2.1.0、MMEngine 0.10.7、MMSeg 1.2.2 和 MMDet 3.3.0。MMCV 从 PyPI 发布源码和固定 SHA256 生成 CUDA 12.8、SM 8.9 wheel。优先使用实例已有 CUDA 12.8 编译工具链，缺失时使用 NVIDIA Conda 的 12.8.1 开发工具包。脚本随后向固定的 REIN head 输入四层合成特征与 100 个解码查询，验收 CUDA 前后向及输入梯度。真实权重和数据验证在 P3 执行。[MMCV 官方构建说明](https://mmcv.readthedocs.io/en/latest/get_started/build.html) · [MMCV 2.1.0 发布包](https://pypi.org/project/mmcv/2.1.0/) · [NVIDIA Conda CUDA 说明](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html#conda-installation)

AutoDL 在提交 `2eb18c2b1eaee0ab7cf537c8a8d50b8c681d0337` 成功安装 MMCV 2.1.0。探测进入 REIN 包初始化后，由 EVA 骨干导入未安装的 `xformers` 而退出，优化更新数仍为 0。复用 `/root/autodl-tmp/outputs/scs_p0_setup_2eb18c2_nP68O8/env/bin/python`。SCS 直接从固定外部源码加载独立的 `ReinMask2FormerHead`，其顶层依赖只来自 PyTorch、MMSeg 及标准库。用同一配置验证 100 个查询、四层特征、真实分类/掩膜/Dice 损失与梯度。REIN 官方复现命令继续使用原有入口。[固定提交的 head](https://github.com/w1oves/Rein/blob/dc063429c4dadc0da9c6252b3db22fc55a9882ab/rein/models/heads/rein_mask2former.py)

## P3 预训练权重恢复

AutoDL 在 `99f368c5b32f623b8cee4eb04e2b274225b5c00c` 读取了锁定的 GTA5 样本，随后因首个 DINOv2 转换文件字节 SHA256 与 Phase16 归档值不同而停止。回传未包含候选文件的实际 SHA256，两线均未执行工程更新。

P3 依次尝试已固定 SHA256 的 Phase16 REIN p16 转换产物和 HPI p16 转换产物。两者使用同一官方 DINOv2 ViT-L/14 源权重和 FP32 bicubic、`align_corners=False` 的 14→16 patch kernel、37→32 位置网格转换。仓库测试比较两套转换实现的张量输出。若候选均不匹配，从校验通过的官方源权重重做 REIN 转换，在本次输出目录记录实际新 SHA256。报告记录每个已检查文件的实际哈希，DINOv3 独立报告供回传。

P3 在提交 `19ced6d05cf0a077e60373fa68a995d9f8231493` 通过。双线原生特征对照、两次源域工程更新、冻结与 checkpoint 重载均通过。正式训练沿用回传中的 HPI p16 和 DINOv3 权重身份。[P3 回传](p3_acceptance.json)

## P4 首批正式训练

每条骨干各运行 A0 和 A4，seed 0，每个正式作业 40,000 更新、每步四张源图。选用物理 batch 4，并按 CPU 配额、RAM 与共享内存配置最多八个 DataLoader worker，固定 batch 的 loss 归约和 Hungarian 采样顺序。首批串行运行，以相同训练负载记录利用率、数据等待和显存。并行调度待这一批真实吞吐回传后决定。

两组各自在同一个 REIN 几何变换后生成原图与 PhotoMetricDistortion 两个视图，每步等权。A4 增加 0.1 权重的末层辅助损失。所有作业使用相同的解码器初始化、源样本序列、随机种子及 AdamW/PolyLR。每千步原子保存训练状态，保留第 10k、20k、30k、40k 步的候选模型。后续先在固定 GTA5 holdout 以源域 mIoU 选 checkpoint，同分取较早步数，再锁定目标评估。P4 只运行源域训练。A2/A5 配置留待下一批，A1 作为历史参照，A3 及共享和位置控制按独立改动推进。

P4 已验收。回传压缩包及 14 个解压文件逐一匹配，四个作业各完成 40,000 步，解码器初始 SHA256 相同。实例在有限内存配额分支测得每作业实际 10 个 worker。整卡 GPU 利用率中位数 78%，峰值占用 8,082 MiB。四个作业的中位吞吐为 8.61–10.71 张源图/秒。[P4 回传摘要](p4_acceptance.json)

## P5 GTA5 留出集选模

每个作业对 10k、20k、30k、40k 的候选在 2,497 张干净 GTA5 留出图上评估。使用原始分辨率、REIN 512 滑窗、341 步幅、单尺度和 patch 对齐。每批推理最多四个窗口，A0 同一骨干的四个候选共用同一批冻结特征。按 19 类整型混淆矩阵计算 mIoU，忽略标签 255，以未舍入 mIoU 最大为准，同分取最早步。每 32 张保存候选各自的混淆矩阵与共同进度，支持按相同提交恢复。

本次产出 16 份候选 mIoU 和四条选定权重记录。在后续目标域和配对诊断作业中引用已验收的 selection.json 所列 checkpoint SHA256。

## P5 锁定权重的 Cityscapes 与源域诊断

GTA5 选模报告和校验文件匹配，16 个候选的整数混淆矩阵重新计算后与报告一致。四个 checkpoint 的 SHA256 与 P4 候选清单匹配。[源域选模回传](p5_source_selection.json)

| 双骨干实验 | 选定步数 | GTA5 holdout mIoU |
|---|---:|---:|
| DINOv2 A0 | 30,000 | 81.1743% |
| DINOv2 A4 | 40,000 | 82.9326% |
| DINOv3 A0 | 40,000 | 82.8102% |
| DINOv3 A4 | 40,000 | 83.9610% |

目标评估只加载四个锁定权重，使用固定 Cityscapes val500、原始分辨率、REIN 512 滑窗/341 步幅和 19 类整数混淆矩阵。源域诊断沿用历史冻结的 128 张 GTA5 留出图，每张在同一 512px 中心裁剪上应用四个固定光度种子。统计四层的 anchor/residual 记忆方差、RMS、归一化方差，及按视图和 GT 类别面积归约的 Write 和辅助责任。前 16 张执行整层关闭和最后层的类别 Value-only 干预，语义分数图差用于效应统计。CE 差值用作确定性效用代理。首图追踪四层共享 Query 的梯度贡献，前三图保存对齐预览。A0 的 SCS 诊断字段为 NA。仅用于 seed 0 配对结果。

P5 回传已验收。9 个归档成员与解压文件一致，四个整数矩阵复算 Cityscapes mIoU 一致，且每个模型的 500 组图像与标签哈希相同。

| 骨干 | A0 GTA5 / Cityscapes mIoU | A4 GTA5 / Cityscapes mIoU | A4 的 Cityscapes 增量 |
|---|---:|---:|---:|
| DINOv2-L | 81.17% / 65.07% | 82.93% / 69.34% | +4.27 个百分点 |
| DINOv3-L | 82.81% / 67.95% | 83.96% / 70.92% | +2.97 个百分点 |

两个 A4 模型四层的原始记忆 anchor 方差均高于 residual。最后层预测效应的归一化 residual 方差也均较高。DINOv3 关闭第 12、16、20 层后，16 张配对诊断图的平均语义 CE 下降。[P5 指标与逐层责任](p5_selected_acceptance.json)

## 双骨干确认轮

为 A0 与 A4 补 seed 1 和 2，复用 seed 0 训练配置及数据划分。每骨干、每 seed 分别训练 A0/A4，每作业 40,000 步，共 320,000 个新增正式更新。seed 1 的 A4 双骨干先各串行做 300 步，再并发各续 300 步。两段都计入训练，比较端到端总吞吐和峰值保留显存。并发总吞吐至少快 5% 且两作业的保留显存峰值之和至多为设备容量的 90% 时继续并发。并发 CUDA OOM 后按保存状态串行继续。训练完成后在同一作业里按原 GTA5 规则锁定八个 checkpoint。

确认轮回传校验通过，17 个归档成员与解压文件一致，8 个作业各完成 40,000 步。两作业并行的端到端吞吐为串行的 1.1372 倍，保留显存峰值之和约 14.48 GiB。32 个源域候选 mIoU 均从整数混淆矩阵复算，八个作业均选 40k。三组 seed 上 A4 相对 A0 的 GTA5 平均增量分别为 DINOv2 +0.84 和 DINOv3 +0.85 个百分点。[训练和选模验收](confirmation_acceptance.json)

确认轮评估只加载八个新选定权重，复用 seed 0 的 Cityscapes val500 滑窗协议并核对相同的图像、标签字节哈希。四个 A4 在同一 128 张 GTA5 留出图上复算原图加四个配对风格视图下的记忆方差及 Write、辅助责任。整层关闭、类别 Value-only 干预、梯度分解和预览已有 seed 0 记录。本次无训练更新。回传后以三组 seed 汇总主要配对结果。
