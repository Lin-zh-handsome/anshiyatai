# 冻结 POD 与 TCN 的预测跨度外插演示

仅做简单的单工况单步直接预测演示，不重新训练。沿用 XForceOnly_1x、8 阶 POD、四帧真实历史、已知载荷和现有 TCN 权重。

训练跨度为 1/2/4/6/8 ms；本次外插为预先指定的 9/10/12 ms，另复评 3/5/7 ms 内插及 8 ms 已见跨度。原有限元采样仍为 1 ms。所有目标均为实际存在的 0–100 ms 帧。

运行于已有服务器项目：

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/robot/miniconda3/envs/lerobot/bin/python variable_timestep_rom_v2_extrapolation_demo_20261204/experiment.py
    /home/robot/miniconda3/envs/shiyi/bin/python variable_timestep_rom_v2_extrapolation_demo_20261204/report.py

前提是现有 data/prepared_v1、outputs/variable_timestep_rom_v2 的 POD 和归一化、以及 2026-11-30 的 selected_best.pt 存在。原始数据、权重和完整位移输出保存在服务器。

源码仅扩展真实时间窗口和已知载荷聚合范围；没有改变已学习网络层、权重或尺度。输入归一化跨度分别为 9/8、10/8、12/8，没有裁剪回训练范围。checks.json 记录与旧实现 1–8 ms 的一致性、时间索引与完整载荷均值核对。

基线使用相同真实历史的原始全场：状态保持 U(t)，常速度 U(t)+跨度×[U(t)-U(t-1ms)]。TCN 从当前历史一次前向预测，不递推，不使用目标真实位移。

输出：outputs/variable_timestep_rom_v2_extrapolation_demo_20261204/。report.md 包含真实结果，summary.csv 是完整全场指标，common_anchor_summary.csv 固定 86 个相同起始时刻。具体单帧演示使用 44–47 ms 历史预测 56/57/59 ms。

独立全场推理命令：

    /home/robot/miniconda3/envs/lerobot/bin/python variable_timestep_rom_v2_extrapolation_demo_20261204/infer.py --input input.npz --out predictions

输入 NPZ：node_ids，history（4×267801×3），history_ms（四个连续整毫秒时刻），loads_x（从0毫秒开始的已知1毫秒载荷数组），target_ms（目标整毫秒数组）。目标必须晚于历史且具有完整载荷覆盖，不再限制为8毫秒。脚本不读取目标真实位移。输出完整位移及节点、时间、POD系数映射。

本次实际结果：9/10/12 ms 全场相对 L2 分别为 8.5371%、21.1775%、61.0733%；冻结模型没有根据这些结果再调参。完整逐帧、逐方法节点 CSV 和二进制位移留服务器，GitHub 保存完整 summary/common_anchor_summary/window_mapping 及 12 ms 节点对照 CSV。
