# 第 13 轮 · Room 1 原始观测与归档核对

2026-11-26。在提取本轮频谱前固定。

- 20181130 的 Room 1 原始 CSI。选择 user10 至 user17，共八人。每人取档案中动作 1、2（Push&Pull、Sweep）、位置 1–5、朝向 1 和 3、重复 1 和 2。共 320 个候选事件。 [Widar3.0 官方数据集](https://tns.thss.tsinghua.edu.cn/widar3.0/)
- 核对顶层解压文件与所属官方 ZIP。user10、11 对应 `20181130_user5_10_11.zip`，user12–14 对应 `20181130_user12_13_14.zip`，user15–17 对应 `20181130_user15_16_17.zip`。要求成员路径唯一，且文件长度与 CRC32 和档案中央目录逐文件一致。审计保存 ZIP 文件名、成员路径、长度、CRC32 和本地内容 SHA256。任一文件缺失或校验失败会排除该事件。
- 复用已固定的六路解码、各路首包相对对齐、0.4 秒短窗、频谱与有效性判据。观测缓存标记 `session=20181130`、`room=1`，收发坐标为名义部署。Room 1 的独立实测外参未核验。 [第 6 轮提取协议](../06/observations_protocol.md)

在项目环境运行 `python -B -m rfread.widar_observations --cohort room1panel`。输出 `room1panel.npz` 与 `room1panel_audit.json`。
