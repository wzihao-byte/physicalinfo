# 第 14 轮 · Room 1 新受试者原始观测

2026-11-26。在提取频谱和查看本轮模型结果前固定。

- 选用 Room 1 的 20181130 user5。官方 `20181130_user5_10_11.zip` 中 user5 的动作 1、2 为 Push&Pull 和 Sweep。该档与 20181127 的 Room 2 同名受试者档案分别核对。原始文件须与 20181130 官方 ZIP 成员路径、长度和 CRC32 一致。 [Widar3.0 官方数据集](https://tns.thss.tsinghua.edu.cn/widar3.0/) · [第 13 轮归档核对](../13/room1_observations_protocol.md)
- 复用 Room 1 的五个位置、朝向 1 和 3、重复 1 和 2，共 40 个候选。固定六路输入、相对首包对齐和五个 0.4 秒分窗。按照既有标准记录每路频谱可用性，保留坐标为名义值。 [原始观测提取协议](../06/observations_protocol.md)
- 六组已有缓存的受试者集合与 user5 无交集。Room 1 user10–17 与 user5 同日采集。该组用于同一归档日期的新受试者复验。

在项目环境运行 `python -B -m rfread.widar_observations --cohort room1check5`，生成 `room1check5.npz` 及逐文件审计 `room1check5_audit.json`。
