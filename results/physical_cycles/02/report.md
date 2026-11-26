# 第 2 轮 · 保留帧内分布，改变点和 Doppler 的配对

2026-11-26

## 从上一轮发现到实验改动

第 1 轮固定 XYZ 后，时序表示的径向速度变化读出反而提高。检验的解释是，问题可能来自每个点的空间坐标和 Doppler 的共同输入，而单独固定一组坐标又改变了边缘分布。我查阅了条件置换中控制分布与变量依赖的做法，并借鉴了 PointNet 对整点顺序不敏感的性质。本轮在有效点之间置换通道值，保持每帧的边缘分布和观测点数。置换只检验这里指定的配对依赖。[条件置换研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC2491635/) · [PointNet 原论文](https://arxiv.org/abs/1612.00593)

分别重排一帧内有效点的 Doppler、重排完整 XYZ 三元组，以及重排完整的五字段点作为实现对照。置换不跨帧或跨受试者，P0′ 的视觉参考、读出设置和五折受试者划分沿用第 1 轮。部分字段置换会产生物理上未必自然的点，比较仅限冻结编码器。

## 结果

类别 × 阶段条件 R²，主检查点种子 0、置换种子 11。

| 改动 | CE (g_4) | CE (t_4) | SupCon (g_4) | SupCon (t_4) |
| --- | ---: | ---: | ---: | ---: |
| 完整输入 | 0.206 | 0.110 | 0.214 | 0.162 |
| 整点重排 | 0.206 | 0.110 | 0.214 | 0.162 |
| 帧内重排 Doppler | 0.193 | 0.101 | 0.207 | 0.152 |
| 帧内重排 XYZ | 0.198 | 0.114 | 0.208 | 0.163 |
| XYZ 固定 | 0.232 | 0.231 | 0.233 | 0.230 |

帧内重排 Doppler 使 CE 的 g₄ R² 下降 0.012，配对 95% 区间 [0.005, 0.020]。SupCon 的 t₄ 下降 0.010，区间 [0.002, 0.019]。换置换种子 29 后，CE 和 SupCon 的 t₄ 降幅分别为 0.008 和 0.011。整点置换保留了配对，结果与原输入一致。保留每帧的坐标分布、只重排 XYZ 后，CE 和 SupCon 的 t₄ 变化区间都跨零。固定 XYZ 的增益没有被置换复现。帧内 Doppler 分布仍提供可读线索，打乱逐点配对的降幅较小。固定坐标的结果可能涉及激活尺度、输入依赖和冻结模型的行为。

同一冻结模型的全窗均值仍然很难读出速度变化。在下一轮，我保留完整点云，单独更换时间聚合方式，并用有单位的视觉腕部位移与速率检验改动能否迁移。

## 代码与复现

```powershell
python -B -m rfread.physical_cycle --round 2
python -B -m rfread.physical_cycle --round 2 --objective supcon
python -B -m rfread.physical_cycle --round 2 --objective random
python -B -m rfread.physical_cycle --round 2 --permutation-seed 29
python -B -m rfread.physical_cycle --round 2 --objective supcon --permutation-seed 29
```

[CE 五折结果](summary_ce_s0_p11.json) · [SupCon 五折结果](summary_supcon_s0_p11.json) · [随机编码器五折结果](summary_random_s0_p11.json) · [第 3 轮报告](../03/report.md)

## 独立复核附记 · 2026-11-26

复用同一批受试者，以模型种子 1、2 和置换种子 11 重跑。Doppler 帧内重排使 CE t₄/CP 的 R² 分别变化 −0.00675 [−0.01563, 0.00199]、−0.01201 [−0.02019, −0.00283]。三种子的点估计同向，种子 1 区间跨零，逐点配对影响较小。三种子都来自固定训练轮数后保存的检查点。 [独立复核及原始落盘结果](../audit_mmfi/report.md)
