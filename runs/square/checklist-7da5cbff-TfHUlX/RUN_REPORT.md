# Square 服务器复现

第一轮已启动，命令见同目录 round1.sh，实际执行记录见 commands.log。

- 提交 7da5cbff8889513f9a183f53a4fc684542426d77，分支 object-credit-square，origin 已同步。
- NVIDIA A100 80GB PCIe，81920 MiB。沿用 /home/wy2025030152/RLinf/.venv。
- Square_D0 为 runs/square/square_d0.hdf5。π0.5 为 /home/wy2025030152/Models/RLinf-Pi05-LIBERO-SFT，tokenizer 为 /home/wy2025030152/.cache/openpi/big_vision/paligemma_tokenizer.model。
- Wan 为 /home/wy2025030152/lerobot/playground/Pretrained_models/Wan2.2-TI2V-5B。WoVR+ 为 /home/wy2025030152/WoVR_Plus_wm_training。
- 沿用已有适配检查点 runs/square/baseline-preflight/{square_pi.pt,square_wan.safetensors,reward.pt}。训练示范 demo_179、demo_795。留出示范 demo_684、demo_137、demo_551、demo_46。

## 第一轮输入与留出检查

- smoke 通过。重新导出 32 个窗口，每个窗口 13 帧和 12 条七维命令。共 2 个成功帧和 414 个未成功帧。计算所得 norm_stats.json 与检查点的原统计文件逐字节一致。
- 相同示范的投影抽查见 ../baseline-preflight/projection-check.png。复用的终局分类器在四条留出示范中将全部 962 帧判为成功，含 6 个实际成功帧。见 ../baseline-preflight/holdout-reward.log。
- 相同 Wan 检查点在留出窗口 demo_137_00024 中的终帧 MAE 为 0.1574，沿用最后观测帧为 0.0224。见 ../baseline-preflight/heldout-wan.png。

## 第一轮 GPU 闭环完成

- SFT 策略 successes=0/2，终局奖励 PPO 策略 successes=0/2。使用种子 42、每回合最多 16 个动作块。
- rl.log 记录 update=1 imagined_terminal_score=0.5065 boundary_values=[0.0, 0.0, 0.0]。生成 terminal.pt 并成功回读。
- parameter-diff.log 记录 action_out_proj.weight 最大绝对变化 2.00420618e-05。
- ppo-gpu.csv 每 250 ms 采样，PPO 期间设备峰值 22433 MiB（21.9 GiB）。

## 第二轮已开始

- web.log 含固定版 CoTracker3 下载、镜像权重下载、Assembly101 demo、track 和 web 命令。人工查看 tracked-demo/review/clip00000.jpg，样片导出 5 个有效窗口，训练一轮得到 web.pt。
- robot.log 记录等预算的 robot 训练，得到 relation.pt 和 relation-scratch.pt。robot-displacement.log 在相同 74 个留出窗口上记录二维归一化位移 MAE，列顺序为工件相对夹爪、工件相对目标柱。随机初始化为 0.31091、0.23261，Web 初始化为 0.31048、0.23267。小规模结果未显示一致提升。
- 纠偏配对采集、校准和完整方法更新尚未执行。第三轮的模拟器分支估值和正式四组实验尚未执行。

## 2026-12-05 第二轮完整方法

在每条示范结束前 20 步恢复相同状态和 XML，分别执行四条沿 x 加减 0.15 的平移命令（限幅到 [-1,1]），再实际执行相同的八条原示范命令。两对用于训练，另四对用于留出检查。采集和训练命令见 continue.sh、continue.log；检查命令见 check_round2.sh、check-round2.log。

- 两对训练样本校准一轮，生成 calibrated.pt。四对留出样本的冻结策略平均平移响应差 Smooth L1 从 0.0000638204 升到 0.0000657056。
- 同一 SFT 起点，校准关系模型，信用权重 0.5，时限两个动作块，Wan 四步，每个边界四次续跑。一次 PPO 更新后保存 full-credit.pt。
- 同种子重放得到相同边界估值 0.505613、0.506605、0.506418。对应差值 +0.000992、−0.000186。边界图像与估值在 full-trace.npz。
Square_D0 successes=0/2
