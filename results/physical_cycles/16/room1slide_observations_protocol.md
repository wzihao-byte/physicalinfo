# 第 16 轮 · Room 1 Slide 波形观测

2026-11-26。在提取频谱或查看模型结果前固定。

- 选用 Room 1 的 20181130 user10–17，延续同一人群和房间。官方档案表在三个 20181130 ZIP 中均将动作编号 4 标为 Slide。本轮只取动作 4、位置 1–5、朝向 1 和 3、重复 1 和 2。八人各 20 个，共 160 个候选事件。 [Widar3.0 官方数据集](https://tns.thss.tsinghua.edu.cn/widar3.0/) · [Room 1 ZIP 归档核验](../13/room1_observations_protocol.md)
- 六路原始文件与官方 ZIP 的唯一成员路径、长度和 CRC32 核对。审计保存内容 SHA256、档案与成员记录。接收器坐标使用名义部署图。保留原有首包相对对齐、五个 0.4 秒窗、归一化频谱与缺测掩码。 [观测提取协议](../06/observations_protocol.md)
- 本轮预定只比较前四窗，中心为 0.25、0.45、0.65、0.85 秒。完成配对要求同一人、位置、朝向的两次候选均保留前四窗的六路完整观测。跨手势按人、位置、朝向核对共有条件。缓存的第五窗供审计沿用统一格式。

在项目环境运行 `python -B -m rfread.widar_observations --cohort room1slide`，得到 `room1slide.npz` 和 `room1slide_audit.json`。
