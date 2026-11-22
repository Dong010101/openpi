# 仿真 PEG 200 场景：PI05 Full Fine Tune

这套配置面向 `/mnt/work/shidong/datasets/raw/peg_in_hole_sim_200_v1/`，训练集固定为
`scene_0001` 到 `scene_0200` 共 200 组；`scene_0201` 到 `scene_0210` 保留为固定留出集。
场景选择记录在
`/mnt/work/shidong/repos/diagnostics/peg_in_hole_sim_200_v1_20261031/training_subset_200_v1.json`。
原始目录和 `lowdim_updated.h5` 目录均不会被训练流程修改。转换阶段读取由符号链接
组成的 staging 目录；训练阶段读取生成的 LeRobot Parquet。

## 配置

- 配置名：`pi05_full_peg_in_hole_sim_200_v1_15hz`
- LeRobot 数据集：`shidong/peg_in_hole_sim_200_v1_15hz`
- 模型：本地 `pi05_base`，全参数微调（不使用 LoRA）
- 状态：TCP xyz、轴角旋转、夹爪状态，共 7 维
- 动作：下一张相机帧的绝对 TCP 位姿和夹爪命令，共 7 维
- LeRobot 标称频率：15 Hz；动作窗口：50 帧
- 全局 batch size：16；FSDP：1；workers：4；seed：42
- 物理 GPU：4、5、6、7，四路数据并行，每卡 batch 4；不切分参数
- 优化器：AdamW，梯度裁剪 1.0；EMA：0.999
- 训练步数：50,000
- 保存间隔：10,000 步
- 保留策略：`keep_period=None`，CheckpointManager 只保留最新 checkpoint

学习率完全沿用真机 PI05 配置：warmup 1,000，峰值 `2.5e-5`，在第 30,000 步
衰减到结束值 `2.5e-6`，之后维持该学习率直到第 50,000 步。

与 `full` 对齐的 LoRA 配置为
`pi05_lora_peg_in_hole_sim_200_v1_15hz_50k`。它只把 PaliGemma 和动作专家切换为
LoRA，并启用对应的冻结过滤器；数据、归一化统计、训练步数、学习率、batch、
EMA、保存间隔、workers、FSDP 和 seed 均与 50k `full` 配置一致。

## 当前转换语义

这次采用已有真机 PI05 兼容链路，尚未改为公共引擎的固定时间 Sample Map。

1. 原始记录复制为 HDF5 兼容副本，图像目录使用链接。
2. `openpi-forte/data_process/scripts/fill_data.py` 在相机时间范围建立 1 ms 网格，
   按最近 `pedal_0 == 0` 保留低维行。TCP 位置线性插值、四元数 SLERP，
   夹爪、力和速度线性插值。该网格是派生缓存，不代表真实 1 kHz 采样。
3. `prepare_peg_in_hole_sim_200_v1.sh` 选择 scene_0001–scene_0200，
   不随机 mask 点位；其余 10 个场景留出。
4. `convert_peg_in_hole_z_to_lerobot.py` 使用每张全局相机帧作为锚点，
   查询最近的 updated state 和腕部图像；动作标签为下一张全局相机帧对应的
   实测 TCP 位姿及夹爪命令。最后一张图只用于构造动作标签。
   图像缩放为 256×256 后写入 Parquet，输出 200 episodes、74,129 个 observation。
5. `compute_peg_norm_stats.py` 对 50 帧动作窗口计算 TCP 相对位姿后的统计。
   `LeRobotFlexivPegDataConfig` 和 `TCPPoseActions` 在训练时执行相同变换：
   位置为未来位置减当前位置，旋转为 `R_action @ R_state.T`，夹爪保持绝对值；
   使用 q01/q99 归一化，状态和动作补齐 32 维，图像变为 224×224。
   两路真实相机启用，第三路相机 mask=false。PI05 不使用力输入。

LeRobot 的 timestamp 为帧序号 / 15；原始相机时间间隔没有被重新采样为严格等间隔，
下一帧动作也不是独立查询物理时间 t+66.67 ms 的动作。末尾 chunk 重复最后动作，
不跨 episode。低维 pedal 过滤并不等于按暂停边界切分图像 episode。

本版没有额外裁剪或补造首尾静止帧。源审计中，210 场景的静止前缀中位数为
0.0175 s，静止后缀中位数为 0 s；采集前 hold 的验证发生在实际记录之前，
不能当作已录制静止段。末尾动作 padding 也不等于补录静止观测。

## 生成数据

环境变量和路径由 `peg_in_hole_z_env.sh` 统一设置。准备脚本会检查 210 个场景，
创建 200 个训练场景的只读 staging 符号链接，调用 Shirun 兼容转换器，再计算
PI05 所需的 TCP/gripper 归一化统计：

```bash
cd /home/shidong/code/openpi
bash examples/flexiv/prepare_peg_in_hole_sim_200_v1.sh
```

转换结果位于：
`/mnt/work/shidong/datasets/lerobot/shidong/peg_in_hole_sim_200_v1_15hz`。
统计文件位于：
`assets/pi05_full_peg_in_hole_sim_200_v1_15hz/shidong/peg_in_hole_sim_200_v1_15hz/norm_stats.json`。

## 启动训练

数据转换和统计完成后，使用：

```bash
cd /home/shidong/code/openpi
CUDA_VISIBLE_DEVICES=4,5,6,7 bash examples/flexiv/train_peg_in_hole_sim_200_v1_full.sh
```

checkpoint 输出目录为：
`/mnt/work/shidong/results/openpi/pi05_full_peg_in_hole_sim_200_v1_15hz/peg_in_hole_sim_200_v1_15hz_pi05_full_v1`。
训练脚本接受 OpenPI 原有的命令行覆盖参数，但默认配置已经固定为 50,000 步、
每 10,000 步保存和只保留最新 checkpoint。

2026-10-31 12:53（北京时间）按用户要求将总步数改为 50,000，
并在原 tmux 会话 `pi05_sim_full_200_v1` 中重新启动，物理 GPU 为 4、5、6、7。
旧 100,000 步运行停止前最后记录到约 763 步，尚未保存 checkpoint；
新运行从 `pi05_base`、step 0 开始。其余训练参数、数据和归一化统计保持一致。
旧日志及启动元数据保留在 `/mnt/work/shidong/results/openpi/logs/pi05_sim_full_200_v1_20261031_123432`。
当前启动日志及配置快照位于 `/mnt/work/shidong/results/openpi/logs/pi05_sim_full_200_v1_20261031_125310_50k`。
实际进入训练的验证状态见
`/mnt/work/shidong/repos/diagnostics/peg_in_hole_sim_200_v1_20261031/training_launch_full.json`。

```bash
tmux attach -t pi05_sim_full_200_v1
tail -f /mnt/work/shidong/results/openpi/logs/pi05_sim_full_200_v1_20261031_125310_50k/train.log
```

## LoRA 训练

截至 2026-11-02，200 场景数据上只有上述 `full` 训练完成；此前的 LoRA 训练运行的是
23 场景 `peg_in_hole_sim_same_15hz` 数据，不是本配置。200 场景 LoRA 尚无 checkpoint。

LoRA 使用与 `full` 相同的归一化统计。若资产已存在，可直接启动：

```bash
cd /home/shidong/code/openpi
CUDA_VISIBLE_DEVICES=4,5,6,7 bash examples/flexiv/train_peg_in_hole_sim_200_v1_lora.sh
```

checkpoint 输出目录为：
`/mnt/work/shidong/results/openpi/pi05_lora_peg_in_hole_sim_200_v1_15hz_50k/peg_in_hole_sim_200_v1_15hz_pi05_lora_50k_v1`。
如需从数据重建 LoRA 的归一化资产，可显式指定配置：

```bash
CONFIG_NAME=pi05_lora_peg_in_hole_sim_200_v1_15hz_50k \
  bash examples/flexiv/prepare_peg_in_hole_sim_200_v1.sh
```
