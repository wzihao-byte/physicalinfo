# 第 7 轮 · Widar3.0 新受试者观测提取

2026-11-26。在生成本轮频谱或查看其模型结果前固定。

复用第 6 轮的原始 CSI 路径、几何、有效窗规则与接收器独立频谱提取。第 7 轮换为 Room 2 的 user1（20181204）和 user6（20181209）。两套档案的动作 1、2 对应 Push&Pull 和 Sweep。每人取五个位置、朝向 1 与 3、各两次重复，预计共 80 个六接收器事件。两人与三名第 6 轮受试者互斥。 [第 6 轮提取协议](../06/observations_protocol.md) [Widar3.0 官方数据集](https://tns.thss.tsinghua.edu.cn/widar3.0/)

运行 `python -m rfread.widar_observations --cohort confirmation`，输出 `confirmation.npz` 和 `confirmation_audit.json`。
