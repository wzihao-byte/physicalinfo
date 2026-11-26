# 第 9 轮 · Room 3 新受试者观测提取

2026-11-26。在生成本轮频谱或运行测试模型前固定。

- 使用 20181211 的 Room 3，受试者为 user7 和 user8。两人均未出现在第 6、7 轮。动作 1、2 对应 Push&Pull 与 Sweep。按第 6 轮固定的五个位置、朝向 1 和 3、重复 1 和 2，得到 80 个候选事件。
- 复用第 6、7 轮的筛选、解码、首包相对对齐、分窗及频谱提取。六个文件中缺少一路的事件记录为排除。原始输入限于本地 CSI。
- 几何字段沿用官方部署图的名义坐标。Room 3 的实际接收器坐标未独立校验。挑战同时改变受试者、采集会话和房间。 [第 6 轮提取协议](../06/observations_protocol.md) [Widar3.0 官方数据集](https://tns.thss.tsinghua.edu.cn/widar3.0/)

在项目环境运行 `python -m rfread.widar_observations --cohort challenge`。
