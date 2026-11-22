# 仿真 PEG：π0.5 LoRA

配置名：`pi05_lora_peg_in_hole_sim_same_15hz`，定义在
`src/openpi/training/config.py`。沿用真机
`pi05_lora_peg_in_hole_z_15hz` 的模型、训练超参数和数据变换，
仅变更数据集、实验名及对应的归一化资产目录。

## 数据检查与转换

- 原始目录：`/mnt/work/shidong/datasets/raw/peg_in_hole_sim_same`
- 23 个场景，464,764 行原始 lowdim；相机完成记录均无失败或丢帧。
- 全局相机 `cam_scene`；腕部相机 `cam_wrist`；机器人字段后缀 `JNheYc`。
- 两路相机 PNG 与 `frames.jsonl` 时间戳逐条一致；实际采样约 15 Hz。
- 训练使用的 TCP、夹爪、力和速度数值全部有限，夹爪状态有效，四元数归一化正常。
- `scene_0012` 存在一对重复毫秒时间戳，两行训练字段完全相同；
  纳秒时间戳递增。保留原数据并直接使用真机插值算法，无需去重。
- `follower_tcp_target_JNheYc` 是不可用的 NaN 占位字段，不参与训练。
  `tcp_pose_cmd_JNheYc` / `leader_tcp_pose_JNheYc` 也不用于动作标签。
- 原始数据只读；兼容副本位于
  `/mnt/work/shidong/datasets/processed/peg_in_hole_sim_same_hdf5_compat`，
  所有原始低维数组逐字节核对，图像目录使用符号链接。

复用真机经过审计的 `fill_data_original.py`：1 ms 时间轴、位置线性插值、
四元数 SLERP、夹爪/力/速度线性插值，最近 pedal 值为 0 时保留。
得到 497,127 行 fill 数据。全部 fill 时间戳及标量经过独立核对，
并用 SciPy SLERP 抽检 2,300 个姿态。

直接调用真机 `convert_peg_in_hole_z_to_lerobot.py`，只覆盖相机和机器人 ID：

- 全局相机帧作为 observation，匹配最近腕部图像和 fill 状态。
- `state[7]` 为当前实际 follower TCP xyz、旋转向量、夹爪状态。
- `actions[7]` 为下一相机帧实际 follower TCP xyz、旋转向量、夹爪命令。
- 每个场景最后一张全局图像仅用于动作标签；不补图、不额外降采样。
- RGB 缩放为 256×256，嵌入 Parquet；LeRobot 时间戳按帧序号 / 15 生成。
- 输出 23 个 episode、7,463 个 observation：
  `/mnt/work/shidong/datasets/lerobot/shidong/peg_in_hole_sim_same_15hz`。
- 任务提示与真机相同：`pick the peg to the hole and insert it fully`。

全部 7,463 帧的 state、下一帧 action、索引和时间戳核对通过；
所有场景各抽检首/中/末帧双相机，共 138 张图像的像素与源图缩放结果完全一致。
相机帧到 pedal 筛选后最近状态的最大距离为 33 ms，沿用真机边界最近值处理。

训练继续复用 `LeRobotFlexivPegDataConfig` 和 `TCPPoseActions`：
位置为 `action_xyz - current_state_xyz`，旋转为 `R_action @ R_state.T`，
夹爪为绝对命令。50 帧窗口在 episode 末尾重复最后动作，不跨场景。
模型使用两路 224×224 RGB，第三路 mask=false；state/action 补齐 32 维。
坐标系沿用源数据的 follower RDK world，不额外施加仿真到真机的坐标变换。

## 训练配置

| 参数 | 值 |
| --- | --- |
| 基座 | 本地 `pi05_base` |
| PaliGemma / 动作专家 | `gemma_2b_lora` / `gemma_300m_lora` |
| LoRA rank / alpha | 16 / 16；32 / 32 |
| Batch / steps | 16 / 50,000 |
| 动作窗口 | 50 |
| 学习率 | warmup 1,000；峰值 2.5e-5；第 30,000 步衰减至 2.5e-6 |
| 优化器 | AdamW，梯度裁剪 1.0 |
| EMA | 关闭 |
| workers / FSDP | 4 / 1 |
| 保存间隔 / seed | 10,000 / 42 |
| Checkpoint 保留 | `keep_period=None`，沿用仓库仅保留最新 checkpoint 策略 |

归一化从仿真数据单独计算，覆盖全部 7,463 个 observation 和
373,150 个窗口动作向量，使用真实 TCP delta 后的 q01/q99。
资产路径：
`assets/pi05_lora_peg_in_hole_sim_same_15hz/shidong/peg_in_hole_sim_same_15hz/norm_stats.json`。
50,000 步是为复现真机配置保留的训练上限，并非针对这 23 条轨迹选出的最优步数；
应结合仿真 rollout 成功率选择训练长度。

## 使用

准备工作已执行后可直接启动训练：

```bash
cd /home/shidong/code/openpi
CUDA_VISIBLE_DEVICES=0 bash examples/flexiv/train_peg_in_hole_sim_same_lora.sh
```

GPU 编号按运行时可用资源选择；若不设置，脚本沿用真机默认 GPU `0,1,2,3`。
`fsdp_devices=1` 表示不切分参数，多卡时使用数据并行。
脚本接受 `--exp-name=...`、`--num-train-steps=...` 等原训练参数。
输出目录：
`/mnt/work/shidong/results/openpi/pi05_lora_peg_in_hole_sim_same_15hz/peg_in_hole_sim_same_15hz_pi05_lora_v1`。

首次从原始数据重建的命令为：

```bash
bash examples/flexiv/prepare_peg_in_hole_sim_same.sh
```

该脚本拒绝覆盖已有 fill 和 LeRobot 数据。它复用本机真机 fill 实现及
diagnostics 中的兼容复制脚本，路径显式写在脚本内。

审计脚本、日志和报告：
`/mnt/work/shidong/repos/diagnostics/peg_in_hole_sim_same_20261028`。
原生 OpenPI loader 已在 CPU 上以 batch=16、workers=4 读取通过：
state `[16,32]`、actions `[16,50,32]`、RGB `[16,224,224,3]`、
prompt `[16,200]`，全部数值有限且第三路相机正确屏蔽。
全部 46 个 episode 首尾边界、15 个原生动作窗口及输出逆变换检查通过。
数据准备阶段仅验证读取；随后已按用户要求启动下述训练。


## 训练启动记录

2026-10-28 20:05（北京时间）通过 tmux 启动，使用物理 GPU 4、5、6、7。
会话 `pi05_peg_sim_lora`，配置和默认超参数不变，W&B offline。
已确认进入训练、四卡持续计算，初始稳定速度约 1.8 step/s。

```bash
tmux attach -t pi05_peg_sim_lora
tail -f /mnt/work/shidong/results/openpi/logs/pi05_peg_sim_lora_20261028_200525/train.log
```

tmux 内按 `Ctrl-b` 后按 `d` 可退出查看并保持训练运行。
日志目录保存启动脚本、配置快照和启动参数；进程结束后写入 `exit_code`。
启动验证记录：diagnostics 目录的 `training_launch_validation.json`。
