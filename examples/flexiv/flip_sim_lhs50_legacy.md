# Flip lhs50：旧数据流程 π0.5 LoRA 重训

2026-11-22：用户反馈 ForcebenchData 数据训练的闭环成功率较低，本次按旧数据流程重训。
这次实验用于比较完整数据流程；尚不能把成功率差异归因于某一条转换规则。

## 数据流程

输入 `/mnt/work/shidong/datasets/raw/flip_sim_lhs50_v1`，包含 scene_0001–scene_0050。
用户已在 2026-11-20 确认该输入经过 remove-begin，先前的 `TRAINING_RUN.json`
也记录了 `upstream_remove_begin=true`。直接复用保留的图片范围，不再次运行静止裁剪。

1. 将 raw H5 重新编码为旧训练环境可读的格式，逐字段检查形状、类型、属性和样本字节一致；相机目录通过符号链接复用。
2. 运行冻结的旧版 `fill_data.py`：以所有保留相机帧的最早／最晚时间建立含端点的 1 ms 网格；按最近邻 `pedal_0 == 0` 保留行；TCP 平移线性、四元数 SLERP，夹爪和 wrench 等字段线性插值。
3. 运行已有的旧版两相机 TCP/gripper 转换器：每个 global 相机帧最近邻匹配 updated H5 和 wrist 图片；动作来自下一个 global 相机帧匹配的从臂实测 TCP 与夹爪命令；RGB 通过 PIL 缩放为 256×256。
4. 每个场景对应一个 episode，声明 15 Hz，沿用旧流程的选帧方式。训练保留全部起点，50 步动作块在 episode 尾部重复最后一个动作。
5. 使用 `compute_peg_norm_stats.py` 重算统计，包含同样的尾部补齐和 `TCPPoseActions` 变换。

原始数据、既有 ForcebenchData 数据和 checkpoint 均有独立路径。本次处理目录：

- updated H5：`/mnt/work/shidong/datasets/processed/flip_sim_lhs50_v1_legacy_update_v1`
- LeRobot：`/mnt/work/shidong/datasets/lerobot/shidong/flip_sim_lhs50_v1_legacy_15hz`
- 冻结的处理脚本、哈希与日志：`/mnt/work/shidong/repos/diagnostics/flip_sim_lhs50_legacy_20261122`

兼容副本与 updated H5 的验证记录分别为 `compatibility_manifest.json` 和 `update_validation.json`。
训练数据验证记录为 `meta/LEGACY_VALIDATION.json`：核对全部数值标签，以及每个 episode
首／中／末样本的原生 reader、尾部 padding、图像像素、归一化和模型输入形状。

本次已完成：989,898 行原始低维数据生成 1,046,420 行 updated H5；
导出 50 个 episode、15,543 个训练起点，归一化累计使用 777,150 个动作向量。
全部导出数值及 150 个原生首／中／末窗口通过验证，原始 H5 文件哈希保持一致。

## 训练参数

配置：`pi05_lora_flip_sim_lhs50_v1_legacy_15hz_50k`。
与前次 ForcebenchData π0.5 实验保持相同模型和优化参数：TCP/夹爪、不输入力、双 LoRA、
π0.5 base 初始化、50,000 步、全局 batch 16、action horizon 50、workers 4、FSDP 1、seed 42、
EMA 0.999；学习率 warmup 1,000、峰值 2.5e-5、30,000 步衰减至 2.5e-6。
每 10,000 步保存，仅保留最新 checkpoint。

区别集中在数据准备、动作时间、有效样本选择和尾部补齐；`require_complete_action_chunks=False`。
两次训练使用各自数据重算统计。此配置从 π0.5 base 开始，不从前次训练 checkpoint 续训。

```bash
bash examples/flexiv/prepare_flip_sim_lhs50_legacy.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 bash examples/flexiv/train_flip_sim_lhs50_legacy_lora.sh
```

准备脚本依赖上述冻结脚本目录，已完成并验证的阶段可以复用；不会覆盖未验证的中间结果。

tmux 会话：`pi05_flip_lhs50_legacy`，GPU 0–3。
日志：`/mnt/work/shidong/results/logs/flip_sim_lhs50_v1_legacy/pi05_flip_lhs50_legacy.log`。
2026-11-22 11:57（北京时间）启动本次任务，运行状态见 processed 目录的 `TRAINING_RUN.json`。
启动脚本将临时文件放在工作盘的 `results/tmp/flip_sim_lhs50_legacy`，避免依赖已满的系统 `/tmp`；
可以通过 `FLIP_TRAIN_TMPDIR` 改路径，Hugging Face 缓存默认使用 `/mnt/work/shidong/cache/huggingface`。
checkpoint 根目录：

`/mnt/work/shidong/results/openpi/pi05_lora_flip_sim_lhs50_v1_legacy_15hz_50k/flip_sim_lhs50_v1_legacy_15hz_pi05_lora_50k_v1`

## 比较时应记录

旧版下一相机帧标签和标称 15 Hz 不保证物理间隔严格恒定；原场景内也不采用 ForcebenchData 的缺测拆段规则。
这些旧行为在本次实验中保留。模型／训练预算相同，实际训练起点数量和被抽到的尾段不同。
最终需用相同场景、初始化和执行协议评测成功率；训练 loss 不作为闭环效果结论。
