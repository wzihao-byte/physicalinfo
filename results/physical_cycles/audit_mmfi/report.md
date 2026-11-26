# MM-Fi 第 1–5 轮独立复核与勘误

2026-11-26

本次复核保全独立审查的原始脚本和结果，从逐受试者误差重算表格，并检查两类参考目标与本地缓存。此前从池化前后得到的读出差别依旧成立。进一步对照后，较强的结论集中在逐帧空间表征 g₄、双腕位移的时间顺序线索，以及视觉参考与留出毫米波观测的统计联系。

## 第 1–2 轮 · 输入和处理链

**手工 Doppler 基线改变了对 t₄ 的判断。** D4 是每帧有符号 Doppler 均值再取四段均值的 4 维特征，D20 是 20 帧带符号均值，D20+A20 再加逐帧绝对 Doppler 均值，共 40 维。手工对照与编码器使用相同的五个受试者折、阶段模板和内层调参。P0′ 缓存内无雷达点的帧在三种手工特征中取零。本表评价 `vr_change`，即基于骨架的近似径向速度在后十帧与前十帧的差。 [手工结果](archive/results/handcrafted_summary.json) · [手工脚本](archive/verify_handcrafted.py) · [P0′ 准备代码](../../p0prime/p0_prep.py)

| 特征 | C R² | CP R² | CP 相对 40 维手工基线的 R² 差 [配对 95% 区间] |
| --- | ---: | ---: | ---: |
| 手工 D4 | 0.30277 | 0.11749 | |
| 手工 D20 | 0.30598 | 0.12440 | |
| 手工 D20+A20 | 0.30638 | 0.12490 | |
| CE s0 g₄ | 0.60840 | 0.20563 | +0.08073 [0.06267, 0.09749] |
| CE s0 t₄ | 0.43308 | 0.10998 | −0.01493 [−0.03134, 0.00198] |
| CE s0 h | 0.02482 | 0.00851 | −0.11640 [−0.14575, −0.08481] |

其中 C 只使用动作类别，CP 进一步使用窗口中心对应的人工重复阶段。CP 的 t₄ 点估计低于两种手工分块或逐帧基线，相对 40 维基线的区间跨零。g₄ 在这一口径下保持正增益。阶段模板在各任务里使用预先取得的动作与阶段信息，因此相关增益用于控制先验，实际部署还需单独验证类别及阶段如何取得。 [第 1 轮结果](../01/summary_ce_s0.json)

**固定 XYZ 的效果取决于表征和模板。** CE s0–s2 的 t₄ 在 CP 下固定 XYZ 后提高 0.112–0.124，在 C 下也提高 0.079–0.108。CE g₄ 在 C 下却下降 0.081–0.089。SupCon t₄ 在 C 下的变化为 s0 −0.0242 [−0.0495, 0.0016]、s1 −0.0315 [−0.0621, −0.0018]。SupCon t₄ 在 CP 下两种子提高约 0.067–0.068。 [CE s0](archive/results/01/summary_ce_s0.json) · [CE s1](archive/results/01/summary_ce_s1.json) · [CE s2](archive/results/01/summary_ce_s2.json) · [SupCon s1](archive/results/01/summary_supcon_s1.json)

第 1 轮的追加对照把质心和帧内形状分别拆开。下表为相对同一冻结编码器完整输入的 CE t₄/CP R² 差。两种干预都保留强度、带符号 Doppler 和点掩码。

| 模型种子 | 仅保留逐帧 XYZ 质心 [配对 95% 区间] | 每帧中心化、保留相对 XYZ 形状 [配对 95% 区间] |
| --- | ---: | ---: |
| 0 | +0.0257 [0.0095, 0.0409] | −0.0131 [−0.0261, −0.0009] |
| 1 | +0.0201 [0.0026, 0.0359] | −0.0170 [−0.0317, −0.0026] |
| 2 | +0.0182 [0.0031, 0.0343] | −0.0162 [−0.0284, −0.0041] |

质心干预的增益小于将 XYZ 全部固定的增益。中心化还改变 XYZ 的分布以及模型的激活，两个干预无法独立识别位置、形状各自的物理因果作用。Doppler 置零与取绝对值也改变了冻结模型的输入分布。 [独立干预脚本](archive/verify_round1.py) · [毫米波输入归一化](../../../rfread/data.py)

**帧内重排的影响较小。** CE t₄ 在 CP 下对 Doppler 帧内重排的变化依次为 s0 −0.0091 [−0.0170, −0.0019]、s1 −0.0067 [−0.0156, 0.0020]、s2 −0.0120 [−0.0202, −0.0028]。三个检查点的点估计同向，s1 区间跨零。整点重排保留所有字段配对，只用于检查实现。三种子复用相同的 40 名受试者，不把它们计为三份独立受试者样本。 [第 2 轮 s0](../02/summary_ce_s0_p11.json) · [第 2 轮 s1](archive/results/02/summary_ce_s1_p11.json) · [第 2 轮 s2](archive/results/02/summary_ce_s2_p11.json)

## 第 3 轮 · 有单位的收益与参考标签

以 SG5、CE s0 为准，位移误差是逐腕对三轴平方误差求和，再对窗口平均并开方。加入半窗差后，左右腕的 RMSE 相对 h 分别降低约 4.4 mm 和 4.3 mm。相比零估计，动作和重复阶段模板本身解释了更大一部分误差。 [第 3 轮逐受试者结果](../03/summary_ce_s0_sg5.json) · [复算结果](numerical_review.json)

| 估计 | 左腕位移 RMSE（m） | 右腕位移 RMSE（m） |
| --- | ---: | ---: |
| 永远输出零 | 0.3247 | 0.3230 |
| CP 模板 | 0.2381 | 0.2355 |
| CP + h | 0.2371 | 0.2347 |
| CP + t 半窗差 | 0.2327 | 0.2305 |
| CP + g 有序四块 | 0.2199 | 0.2197 |

窗口相邻参考位置的 19 段间距合计 1.9 s。raw、SG5、SG9 的双腕合并平均速率为 0.7354、0.6215、0.5086 m/s。原始与两种平滑之间的变化展示了标签对估算方式的敏感度，现有视觉数据缺少独立噪声参考，无法由这三项差值估算真实运动误差。SG5 下双腕 120,960 个「腕 × 窗」中，约 11.12% 的端点均值差小于 1 mm，这个比例包含相对骨盆运动微小或来回运动后回到起点的窗口。 [视觉目标代码](../../../rfread/physical_targets.py) · [视觉参考审计](../visual_reference_audit.json)

较早的活动腕速率目标另有“冻结”规则。单条录制在某腕的全部相邻骨架位移中，最大值小于 10⁻⁶ m 时标为冻结。一个动作中至少 20/40 人该腕冻结，该腕就不参与这个旧目标。按缓存骨架重算，A07、A13、A17 的右腕和 A08、A14、A18 的左腕各有 40/40 条冻结，活动腕选择与原目标报告一致。该规则使用全体参考骨架定义历史目标。第 3 轮两腕均计分，没有按动作删腕。两个阈值对应不同统计单位与量。 [旧目标代码](../../../rfread/targets.py) · [活动腕定义](../../targets_report.json) · [复算计数](numerical_review.json)

第 1、2、4、5 轮使用的 P0′ 径向参考对**整条录制**先做 SG5 平滑再差分，窗边可使用相邻窗外参考帧。第 3 轮的新双腕参考只在 20 帧窗内平滑。上述各项均是离线评估。发布骨架来自视觉检测、三角化与含平滑和人体结构约束的优化。 [P0′ 目标代码](../../p0prime/p0_prep.py) · [MM-Fi 主论文 §4.3](https://proceedings.neurips.cc/paper_files/paper/2023/file/3baf7a39d07e9f4f1e258a412df94521-Paper-Datasets_and_Benchmarks.pdf#page=6)

## 第 4–5 轮 · 跨模态结果和采样边界

第 4 轮的 C 模板雷达 RMSE 为 0.239112 m/s，输入实测视觉状态后为 0.210580 m/s，绝对差为 0.028532 m/s，相对 C 模板的平方误差降幅为 22.44%。CP 条件改用更强模板后，误差增益为 13.83%。每折状态到雷达的两段线性流程在训练受试者上拟合。这个 22.44% 仅描述给定视觉代理、点云聚合、分块、模板、读出器和样本的经验表现。它既无普适上下界的保证，也无法估计其他真实运动状态能预测多少雷达信号。 [第 4 轮结果](../04/results.json) · [实现](../../../rfread/physical_holdout.py)

径向状态按从相机原点指向各关节的近似视线计算，当前流程未应用毫米波至相机的外参。雷达目标是点云带符号 Doppler 的块级均值，且发布点云聚合约 0.5 s。所测关系来自同窗的独立视觉与雷达记录，两者的物理参考点、时间响应和位置误差均可能不同。60,090 个共同有效窗口中有 240,360 个块，仍用完整受试者作统计单位。 [第 4 轮协议](../04/protocol.md) · [MM-Fi 作者论文与附件](https://proceedings.neurips.cc/paper_files/paper/2023/file/3baf7a39d07e9f4f1e258a412df94521-Supplemental-Datasets_and_Benchmarks.pdf)

第 5 轮在这套零时移、固定岭回归和投影参考下，CSI 池化前四段、半窗差及复合相位特征都未达到本轮预定推进门槛。仅用复合 CSI 频带功率和所得 C 增益为 0.00236 [0.00107, 0.00359]，对应 RMSE 改善约 0.00028 m/s，加入人工阶段后区间跨零。现有检验约束的是这些 CSI 输入、检查点与读出路径可达的误差，不足以把失败归因给数据集本身、某个传感器的硬性限制或某个单一处理步骤。 [第 5 轮数据](../05/results.json) · [第 5 轮协议](../05/protocol.md)

**用相邻幅度差检查保存顺序。** 审查草稿所列跨边界与帧内差之比 1.01、相邻约 2.2 dB、相隔九包约 2.8 dB 在归档中缺少计算脚本和抽样口径。使用明确口径复算所有本地 CSI 幅度缓存，跨帧边界的末包到下一帧首包差为 2.3926 dB，同帧相邻包差为 2.3907 dB，帧内首末包差为 2.9864 dB，前两者之比为 1.00081。这里对所有记录、天线、子载波的幅度绝对差求算术均值。两类复核均只表明帧边界的平均幅度差未明显放大。MM-Fi 作者说明发布 CSI 来自滑动平均后约 100 Hz 的流，再组织成每帧十个包。幅度差没有逐包硬件时间戳，无法证明均匀采样。差值还混合运动、时间相关、预处理和系统噪声，无法由这些数直接估计噪声量。 [缓存复算代码](recompute.py) · [复算结果](numerical_review.json) · [MM-Fi 补充材料 A.10](https://proceedings.neurips.cc/paper_files/paper/2023/file/3baf7a39d07e9f4f1e258a412df94521-Supplemental-Datasets_and_Benchmarks.pdf)

## 统计口径和证据范围

- 五折各留出每个环境的两人，共 8 人，另外 32 人训练。4 个环境各 10 人，环境与人员在这套采集中绑定，因此检验的是**已有环境内换人**。重叠窗口来自同一录制，区间按受试者配对并在环境内重采样。 [划分代码](../../../rfread/common.py) · [配对区间代码](../../../rfread/physical_cycle_metrics.py)
- 已有 CE、CE+SupCon 检查点是固定 30 轮训练结束时保存的最后一次模型，未按测试精度择优。随机编码器的 BN 统计量仅用训练窗口重估。第 1–3 轮按训练人内折选择 `0.0001–10` 六档岭正则，低方差特征按内训练切分过滤。第 4–5 轮使用平均平方损失的固定岭权重 0.01。 [训练实现](../../../rfread/train.py) · [第 1–3 轮读出](../../../rfread/physical_probe.py) · [第 4 轮设置](../04/protocol.md)
- 第 1–5 轮属于同一批受试者上的迭代探索，没有整套先验注册记录。第 4、5 轮各自留有运行前备忘，实际意义门槛分别为 0.02 和 0.01，且都要求配对区间下界高于零。前几轮同时筛查多项表征、干预、任务与模板，区间未做全系列比较的多重性校正。独立脚本用已有的其他种子检查点和新增对照重跑，仍复用原人群，作用是检查结果在相同人群和设置下能否复现。 [第 4 轮协议](../04/protocol.md) · [第 5 轮备忘](../05/protocol.md)
- 证据来自逐折结果、缓存与作者材料。本次全缓存核对复现了冻结腕规则和上述 CSI 幅度统计，未进行全量公开原文件逐包重新解码、独立硬件时标测量、外参标定或噪声标定。第 1–3 轮与第 4–5 轮的误差分母和有效样本不同。 [本次复算结果](numerical_review.json)

## 归档和复现

指定临时目录中的两个 Python 脚本、六份日志和 187 份逐折或汇总 JSON 已逐字节归档，共 195 个文件、6,246,846 字节。清单记录原路径、相对路径、字节数和 SHA-256。复制时与源文件逐一匹配，复算脚本也重新核对归档校验值。可直接使用已落盘数据复核相对增益和置信区间。原始 CSI、雷达与视觉数据、生成缓存和训练权重由原项目路径提供。 [校验清单](archive_manifest.json) · [数值复算程序](recompute.py)

在项目根目录使用带 NumPy 的 Python 运行下列命令。第一条只读取项目数值文件，把复算结果写到临时文件。第二条另核查本机 D 盘缓存，重建完整数值复核文件。

```powershell
python -B results/physical_cycles/audit_mmfi/recompute.py --out (Join-Path $env:TEMP 'mmfi-numerical-replay.json')
python -B results/physical_cycles/audit_mmfi/recompute.py --cache 'D:\datasets\mmfi\readout_cache'
```

如果需要重新提取特征，复制两个归档脚本到新的临时目录后运行，以保留归档校验值。脚本会在自己的目录下写 `results/`，而且 `verify_round1.py` 会跳过该目录中已有的逐折结果。原脚本保留上游绝对项目路径，换机器需调整两处 `sys.path`、手工脚本的 `ROOT` 及主项目中的数据与权重路径。GPU 重跑使用原 `CSI2PointCloud` 环境和 CUDA，毫米波检查点来自 `D:\datasets\mmfi\readout_runs`，点云及骨架缓存来自 `D:\datasets\mmfi\readout_cache`。已有 P0′ 准备文件在仓库内，用于提供匹配窗口、标签、阶段和手工 Doppler 数组。 [原始运行说明](../../../README.md) · [原审查脚本](archive/verify_round1.py)

```powershell
$reviewReplay = Join-Path ([System.IO.Path]::GetTempPath()) ("mmfi-audit-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $reviewReplay | Out-Null
Copy-Item -Path 'results/physical_cycles/audit_mmfi/archive/verify_*.py' -Destination $reviewReplay
$reviewHandcrafted = Join-Path $reviewReplay 'verify_handcrafted.py'
$reviewAblation = Join-Path $reviewReplay 'verify_round1.py'
python -B $reviewHandcrafted
python -B $reviewAblation ce 0 extra
python -B $reviewAblation ce 1 extra
python -B $reviewAblation ce 2 extra
python -B $reviewAblation supcon 1
python -B $reviewAblation ce 1 round2
python -B $reviewAblation ce 2 round2
```
