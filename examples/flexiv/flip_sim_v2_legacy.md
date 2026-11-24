# Flip sim v2：20 组旧流程 π0.5 LoRA

输入：`/mnt/work/shidong/datasets/raw/flip_sim_v2/scene_0001`–`scene_0020`。
2026-11-23 检查了全部 20 个相机完成标记、RGB/depth/frames.jsonl 清单、
H5 必需字段、有限值、时间戳和四元数；共 332,838 行低维数据、10,656 张 RGB。

使用上一轮冻结的旧数据处理算法：在独立副本中执行 remove-begin（也裁剪末尾静止帧），
再运行 fill_data，最后导出 LeRobot 数据和重新计算归一化统计。
remove-begin 阈值为 1 mm / 0.05 rad；fill_data 使用含端点的 1 ms 网格、
最近邻 pedal_0 == 0 过滤、TCP 平移线性插值和四元数 SLERP，其余字段线性插值。
原始上传数据保留，相机裁剪只操作处理目录中的逐文件符号链接。

每个 global 帧最近邻匹配 H5 和 wrist 图像；RGB 沿用 PIL resize 到 256×256。
输入为当前实测 TCP xyz/轴角和 ee_state，动作标签为下一相机帧的实测 TCP
xyz/轴角和 ee_command。每个场景一个 episode，标称 15 Hz；50 步动作块在
episode 尾部重复最后一个动作，`require_complete_action_chunks=False`。
训练 prompt 沿用 `flip the yellow block against the cube`。

配置：`pi05_lora_flip_sim_v2_legacy_15hz_50k`。
从 π0.5 base 开始，双 LoRA、50,000 步、batch 16、horizon 50、seed 42、
EMA 0.999、workers 4、FSDP 1；学习率 warmup 1,000、peak 2.5e-5、
30,000 步衰减至 2.5e-6。每 10,000 步保存，只保留最新 checkpoint。
π0.5 不输入力，模型及优化参数与上一轮相同。

```bash
bash examples/flexiv/prepare_flip_sim_v2_legacy.sh
CUDA_VISIBLE_DEVICES=4,5,6,7 bash examples/flexiv/train_flip_sim_v2_legacy_lora.sh
```

路径与运行入口：

- 处理数据：`/mnt/work/shidong/datasets/processed/flip_sim_v2_legacy_update_v1`
- LeRobot 数据：`/mnt/work/shidong/datasets/lerobot/shidong/flip_sim_v2_legacy_15hz`
- 冻结脚本和来源校验：`/mnt/work/shidong/repos/diagnostics/flip_sim_v2_legacy_20261123`
- 验证报告：LeRobot 目录的 `meta/LEGACY_VALIDATION.json`
- 日志：`/mnt/work/shidong/results/logs/flip_sim_v2_legacy`
- tmux：`pi05_flip_sim_v2_legacy`，物理 GPU 4–7
- checkpoint 根目录：`/mnt/work/shidong/results/openpi/pi05_lora_flip_sim_v2_legacy_15hz_50k/flip_sim_v2_legacy_15hz_pi05_lora_50k_v1`

处理脚本依赖上述冻结脚本目录。共享验证器和训练脚本增加场景数参数，默认仍是
50；本次明确设为 20。模型输入和动作语义沿用既有 TCP policy 变换。

本次处理结果：remove-begin 删除 176 张 RGB 及对应深度帧，保留 10,480 张
RGB；fill_data 生成 350,685 行并通过数值校验。导出 20 个 episode、5,220 个
样本起点，归一化使用 261,000 个动作向量；全部导出数值和 60 个首／中／末
原生动作块的图像、动作、尾部补齐及模型输入检查通过。
训练状态与退出码保存在处理目录的 `TRAINING_RUN.json`。
