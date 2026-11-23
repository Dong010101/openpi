# Flip 力修正版：旧流程 π0.5 LoRA

输入为 `/mnt/work/shidong/datasets/raw/flip_sim_lhs50_v1_force_rawgravity_v1`。
50 个 H5 已按上传清单核对 SHA-256，包含 989,898 行；两路合计 31,746 张 RGB
和同数量的深度 PNG。力字段使用 raw_gravity_tcp_v1，其余原始通道保留。

本轮按用户要求重新执行旧版 remove-begin，然后 fill_data、LeRobot 转换及归一化。
π0.5 使用两路 RGB、TCP 位姿和夹爪状态；不输入力。更换力字段本身不会改变该模型
的训练输入，因此保留帧集合、训练输入与上一轮的实际差异也记录在审计目录。

处理规则：

- HDF5 兼容性转换逐字段校验，原始 H5 保持不变。
- 在独立相机目录中建立逐文件符号链接，原版 remove-begin 只删除这些链接。
  每路相机分别按相邻实测 TCP 判断首尾运动，阈值 1 mm / 0.05 rad。
- fill_data 使用保留图像时间范围内的 1 ms 网格、最近邻 pedal_0==0 过滤、
  TCP 平移线性插值与四元数 SLERP；力、夹爪及速度沿用线性插值。
- 原版两相机转换规则：最近 H5 与 wrist 图像匹配，下一相机帧的实测 TCP/夹爪
  命令作为动作，PIL RGB 缩放至 256×256；每场景一个 episode，标称 15 Hz。
- 50 步动作块在场景末尾重复最后一个动作，重新计算本轮归一化统计。

训练配置 `pi05_lora_flip_sim_lhs50_v1_rawgravity_legacy_15hz_50k` 与上一轮
`pi05_lora_flip_sim_lhs50_v1_legacy_15hz_50k` 的模型及训练参数相同：
π0.5 base 初始化、双 LoRA、50,000 步、batch 16、horizon 50、seed 42、EMA 0.999、
workers 4、FSDP 1，学习率 warmup 1,000 / peak 2.5e-5 / decay 30,000 / final 2.5e-6。
只更换数据、归一化、实验与 checkpoint 路径和来源元数据。

路径：

- 处理产物：`/mnt/work/shidong/datasets/processed/flip_sim_lhs50_v1_rawgravity_legacy_update_v1`
- 训练数据：`/mnt/work/shidong/datasets/lerobot/shidong/flip_sim_lhs50_v1_rawgravity_legacy_15hz`
- 审计脚本与来源：`/mnt/work/shidong/repos/diagnostics/flip_sim_lhs50_rawgravity_legacy_20261122`
- 日志：`/mnt/work/shidong/results/logs/flip_sim_lhs50_rawgravity_legacy`
- 运行状态：处理目录中的 `TRAINING_RUN.json`
- tmux：`pi05_flip_rawgravity_legacy`，GPU 0–3

```bash
bash examples/flexiv/prepare_flip_sim_lhs50_rawgravity_legacy.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/flexiv/train_flip_sim_lhs50_rawgravity_legacy_lora.sh
```

该流程复现旧版时序和尾部策略，不包含 image_ready 可用时间修复或新的恢复监督。

本轮处理核对：50 场景均通过 HDF5 兼容与 fill_data 校验，989,898 行生成
1,046,420 行 updated H5。旧版裁剪删除 560 张 RGB 及对应深度帧，保留 31,186 张
RGB；100 个相机目录的保留文件名均与上一轮一致。50 场景的填充后时间戳、TCP
和夹爪字段逐值相同，50 场景的力字段均已改变。最终模型输入比较另见审计目录的
`pi05_input_comparison.json`。

最终导出 50 个 episode、15,543 个样本起点，150 个原生动作块验证通过。
全部导出数值与 RGB 字节均与上一轮 legacy 数据一致，重算的 norm_stats.json
SHA-256 也相同。因此这次按用户指令启动的是相同 π0.5 输入与训练参数的重训，
不构成力信号修正对 π0.5 的独立实验。
