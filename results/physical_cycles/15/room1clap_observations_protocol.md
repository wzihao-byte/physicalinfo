# 第 15 轮 · Room 1 Clap 波形观测

2026-11-26。在提取频谱和评分前固定。

- 用 Room 1 的 20181130 user10–17，固定人与房间，换成 Clap 手势。官方档案表在三个 20181130 ZIP 中均将编号 3 标为 Clap。本轮只选择动作 3，位置 1–5，朝向 1 和 3，重复 1 和 2。八人各 20 个，共 160 个候选。 [Widar3.0 官方数据集](https://tns.thss.tsinghua.edu.cn/widar3.0/) · [第 13 轮 ZIP 归档核验协议](../13/room1_observations_protocol.md)
- 沿用 Room 1 档案映射。六路文件均须与官方 ZIP 的唯一成员路径、长度及 CRC32 一致。审计记录内容 SHA256、档案、成员和接收器窗口可用性。
- 保留已经固定的独立接收器解码、相对首包对齐、五个 0.4 秒分窗、频谱与缺测规则。部署坐标为名义值。 [第 6 轮提取协议](../06/observations_protocol.md)

运行 `python -B -m rfread.widar_observations --cohort room1clap`，生成 `room1clap.npz` 及 `room1clap_audit.json`。
