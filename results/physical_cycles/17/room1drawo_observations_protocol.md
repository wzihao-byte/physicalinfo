# 第 17 轮 · Room 1 Draw-O（水平）原始观测

2026-11-26。在提取频谱或查看模型结果前固定。

- 选用 Room 1 的 20181130 user10–17。官方档案表在这三份 20181130 ZIP 中均将动作 5 标为 Draw-O（Horizontal）。本轮只取动作 5、位置 1–5、朝向 1 和 3、重复 1 和 2，共 160 个候选事件。 [Widar3.0 官方数据集](https://tns.thss.tsinghua.edu.cn/widar3.0/) · [Room 1 ZIP 归档核验](../13/room1_observations_protocol.md)
- 沿用 Room 1 的档案映射。六路文件分别与唯一官方 ZIP 成员核对长度和 CRC32。审计保存档案成员与本地内容 SHA256。接收器坐标采用名义部署。 [第 6 轮提取协议](../06/observations_protocol.md)
- 比较采用固定的前四个 0.4 秒窗，中心为 0.25、0.45、0.65、0.85 秒。每个同人、位置、朝向条件须保留两次完整六接收器观测，才进入配对。按人、位置、朝向审计与既有动作的共有支持。缓存沿用原五窗结构。

在项目环境运行 `python -B -m rfread.widar_observations --cohort room1drawo`，生成 `room1drawo.npz` 与 `room1drawo_audit.json`。
