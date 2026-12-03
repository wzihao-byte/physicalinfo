# physicalinfo

项目研究如何从射频信号读出带有可验证物理含义的人体运动，并评估这些运动量对跨人、跨房间的人体动作识别有何帮助。

**当前研究判断**优先验证第二个接收视角增加了哪一个人体运动分量。近期场景聚焦固定区域内的单人接近、远离、转向和通过事件。[RF 人体感知研究方向与应用优先级](docs/rf-human-sensing-priorities.md)

**人体识别主线**包括 MM-Fi 动作分类、类内人体运动，以及 OPERAnet 的有独立运动参考方向读出。新的 27 类动作基准同时留出测试房间及其中人员，已保存逐录制预测、分房间结果和复现入口。[人体动作识别整房留出](results/human_recognition/mmfi_room_holdout/report.md) · [早期人体动作分类](RESULTS.md) · [人体近似同路往返](results/physical_cycles/25/report.md)

**墙后人体位置与姿态**从复现 UWB-TWHP 穿墙 UWB 雷达基线入手。第 1 轮由作者发布的逐窗预测重算出全部公开指标，并发现受试者划分的退化来自新录制而非新人体，新录制上的位置偏向训练常去的地面位置，四肢姿态接近动作模板。[UWB-TWHP 复现第 1 轮](results/uwb_twhp_repro/report.md)

第 2 轮按字节范围只取回 H1 单人试次和空场背景（约 20 GiB），原始数据上的推理与发布结果逐窗一致。随后用物理读出和已知干预做了检验：距离大致随人体回波时延移动；方位不随按阵列几何转动的回波移动，依赖各通道自身的特征；走、踢、弯腰靠时间变化识别。[UWB-TWHP 第 2 轮](results/uwb_twhp_repro/report_r2.md)

- `PROTOCOL.md` 是当前实验协议，覆盖输入、目标、划分和主要对照。
- `rfread/` 是训练、特征提取、数据审计、对齐和读出评估的 Python 源码。
- `run_all.sh`、`run_folds.sh` 和 `run_lag.sh` 是实验驱动脚本。
- `results/` 收录实验报告、复核脚本和选定的汇总指标。
- 根目录的《无线感知表征中的物理运动信息——研究主线》是 Claude Docs 原始 Markdown 导出。
- `docs/` 保存另一版科研主线、第 4 折分析，以及《速度向量目标：现状梳理、诊断与改进方案》；对应的诊断脚本与输出（A、B0、B、C、D）在 `results/velocity_diag/`，池化前后读出实验（P0′）在 `results/p0prime/`。嵌入图可在 [Claude Docs 原文](https://claude.ai/code/artifact/1e603f19-cd04-496f-b469-3bbc6fcc26a8) 查看。
- [mmNorm 复现第 1 轮](results/mmnorm_repro/report.md)（2026-12-01 归档，物体几何支线收束）在 MITO 77 GHz 原始扫描上重跑官方三阶段，并用真实测量子集检验孔径位置、采样数和追加观测对可恢复曲面的影响。环境与数据在 `D:\rf_repro`，见 [setup](results/mmnorm_repro/setup.md)。
- [连续科研实验报告](results/physical_cycles/README.md) 记录毫米波消融、Widar3.0 跨房间留出接收器预测和 OPERAnet 射频与视觉运动检验。[MM-Fi 独立审查](results/physical_cycles/audit_mmfi/report.md) 保存了多种子与手工 Doppler 基线复核。[MM-Fi 整环境留出](results/physical_cycles/audit_environment/report.md) 使用相同的 60,090 个窗口检验跨环境预测。[Room 1 公共曲线复核](results/physical_cycles/audit_widar_common/report.md) 对照了不同手势的三路增益。

## 实验环境和现场数据

代码沿用 Windows 上的 `CSI2PointCloud` Conda 环境及 Git Bash。依赖包括 Python、NumPy、SciPy、scikit-learn、matplotlib 和带 CUDA 的 PyTorch。原始运行记录使用 Quadro RTX 5000。

| 内容 | 本机位置 |
| --- | --- |
| MM-Fi 原始数据 | `D:\MMFi_Dataset` |
| 预处理缓存 | `D:\datasets\mmfi\readout_cache` |
| 模型权重与导出特征 | `D:\datasets\mmfi\readout_runs` |
| 动作分段 CSV 的运行路径 | `D:\datasets\mmfi\raw_drive\MMFi_action_segments.csv` |

上表路径沿用原实验配置。GitHub 快照提供代码、协议、报告及选定汇总。复跑需要按各报告的输入说明另行取得原始数据并配置本机路径。旧报告中的原始数据、逐窗结果、模型权重与缓存链接指向本机归档。
