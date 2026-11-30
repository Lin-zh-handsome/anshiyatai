# TCN 继续训练与跨度加权对照

复用 variable_timestep_rom_v2/ 及 variable_timestep_rom_v2_optimization/。保持原条件 TCN 结构与单次直接预测任务。

服务器运行：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/robot/miniconda3/envs/lerobot/bin/python variable_timestep_rom_v2_tcn_refinement_20261130/experiment.py
/home/robot/miniconda3/envs/shiyi/bin/python variable_timestep_rom_v2_tcn_refinement_20261130/report.py
```

两个匹配训练预算的实验从原 weighted_v2.pt 出发，每组 1200 轮。只用已见跨度选择最优权重和版本，随后评测 3/5/7 ms。训练使用两个 CPU 进程，每个 2 线程；不占用现有繁忙 GPU。

输出：outputs/variable_timestep_rom_v2_tcn_refinement_20261130/。完整协议见 protocol.json，选型见 selection.json。权重保存在服务器。

没有重新拟合 POD，没有使用岭回归，也没有 Rollout（多步递推）。

## 输入与独立推理

需要服务器已有 data/prepared_v1/、outputs/variable_timestep_rom_v2/ 的 POD 文件，以及原 weighted_v2.pt。单独预测命令：

    /home/robot/miniconda3/envs/lerobot/bin/python variable_timestep_rom_v2_tcn_refinement_20261130/infer.py --input input.npz --out predictions

输入 NPZ 包含 node_ids、history（4×节点数×3）、history_ms（四个连续整毫秒时刻）、loads_x（1 ms 已知载荷）、target_ms。每个目标独立从真实历史预测，不递推。权重和数据均留在服务器。

本轮结果：普通继续训练被已见跨度监控选中，3/5/7 ms 平均全场相对 L2 从 3.41074% 降至 2.20070%（降低 35.48%）；跨度加权组为 2.26161%。源结构保持不变。GitHub 中 training_curve.csv 每 20 轮保留一次真实训练记录；完整每轮日志和全跨度节点 CSV 留服务器。绘图脚本使用服务器的完整日志。已发表过的留出跨度复评不构成新的独立测试集。
