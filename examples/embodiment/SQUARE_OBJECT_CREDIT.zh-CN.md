# MimicGen Square 动作信用分配：实现进度与服务器实验清单

截至 2026-12-02，研究分支已具备从仿真数据导出、策略训练到仿真评测的代码入口。下一项里程碑是在 GPU 上加载完整 π0.5 和 Wan2.2-TI2V-5B 权重，完成一次想象轨迹生成、PPO 更新和策略回读评测。当前尚无端到端成功率或相对基线的提升结果。[对应源码（edd49b2）](./square_object_credit.py)

## 一、已经实现到哪一步

| 环节 | 当前实现 | 已经验证的范围 |
| --- | --- | --- |
| Square 仿真与数据导出 | 在 MimicGen 的方形螺母套柱任务中重放示范，导出固定相机画面、七维动作、夹爪／工件／目标柱的二维坐标和成功标记。 | 已实际执行并重放一段仿真动作，导出 13 帧、12 条相邻帧间命令，并用该窗口更新了一次对象关系小模型。 |
| Web 预训练与对象中心转移 | 用无动作标注的对象轨迹预训练相对运动，再用机器人命令预测工件相对夹爪、相对目标的位移。预测结果修正 Wan 生成的画面，供策略选择下一步动作。 | CPU 已验证离线拟合、帧与动作对齐及修正接口。真实 Web 视频的跟踪和规模化预训练待做。 |
| 冻结策略的纠偏校准 | 在成对偏移样本中，对齐每次执行的初态与首段动作，比较实测与想象画面引起的下一动作块平均平移响应，用差异更新关系网络。 | 已用可控响应函数验证校准项产生有效梯度。真实配对样本与完整 π0.5 的校准效果待测。 |
| π0.5、Wan 适配与终局评分 | 已有 Square 动作统计、π0.5 监督微调、Wan 七维动作条件训练、图像终局分类器训练入口。 | 已验证小数据上的终局分类器拟合及 Wan 动作嵌入接口。完整权重的适配、显存峰值和留出集表现待测。 |
| 想象中的 PPO 与动作信用 | 从每个动作块边界出发，在原时限内采样后续轨迹，平均终局分类器评分，再用相邻边界估值之差估计动作贡献。设置信用权重可切换到终局奖励基线。 | 可控测试中，先引入偏差、再补救的成功轨迹得到先负后正的信用。轻量替代模型已走通 PPO 更新。完整模型产生的信用是否准确仍待检验。 |
| 策略回到仿真评测 | 加载策略检查点，在 Square 中闭环执行，按每回合最后执行状态的模拟器成功标记统计成功次数和总回合数。 | 仿真环境与七维动作执行已验证。完整策略检查点的闭环成功率待测。 |

当前实现使用一台固定外部相机。腕部图像和本体状态输入在各阶段均置零。程序为单进程，RL 阶段将策略和世界模型放在同一个指定设备上；首次完整更新时应记录该设备的显存峰值。

## 二、服务器第一轮：先打通终局奖励基线

这一轮只需 Square 的数据和模型资产，可独立于 Web 轨迹及纠偏样本开展。准备 RLinf 可加载的 π0.5 权重及 tokenizer、原始 Wan2.2-TI2V-5B 权重、含模拟器状态和场景 XML 的 Square_D0 HDF5。环境需能导入 RLinf 的 OpenPI、WoVR+、MimicGen、robomimic 和 robosuite，并能离屏渲染。[WoVR+ 对应版本](https://github.com/youmo445/WoVR_Plus_wm_training/tree/7f5645553407376148fbf66436887b6bed778315)

在研究分支的仓库根目录使用 Bash。将以下四个路径换为服务器实际位置。示例采用 HDF5 的 train 掩码；若数据文件没有该掩码，先按完整示范分出训练集，再对训练文件执行导出。

```bash
S=examples/embodiment/square_object_credit.py
DATA=/datasets/square_d0.hdf5
PI=/models/pi05
WAN=/models/Wan2.2-TI2V-5B
WOVR=/repos/WoVR_Plus_wm_training
export PYTHONPATH="$PWD:$WOVR:${PYTHONPATH:-}"
mkdir -p runs/square
D="$PWD/runs/square"

python "$S" smoke
python "$S" export --data "$DATA" --split train --output "$D/train"
python "$S" stats --data "$D/train/windows" --output "$D/norm_stats.json"
P=(--policy "$PI" --stats "$D/norm_stats.json" --device cuda)
python "$S" sft "${P[@]}" --data "$D/train/windows" --output "$D/square_pi.pt"
python "$S" wan --wan "$WAN" --device cuda --data "$D/train/windows" --output "$D/square_wan.safetensors"
python "$S" reward --device cuda --data "$D/train/windows" --output "$D/reward.pt"
```

继续使用同一份归一化统计。下面的两块想象时长、一次更新和两回合评测用于检查接口与检查点；正式实验应单独确定任务时限、生成步数、训练预算及评测回合数。

```bash
R=("${P[@]}" --resume "$D/square_pi.pt" --wan "$WAN" --world "$D/square_wan.safetensors"
   --reward "$D/reward.pt" --data "$D/train/starts")
E=("${P[@]}" --data "$DATA" --horizon 16 --seed 42 --epochs 2)
python "$S" eval "${E[@]}" --resume "$D/square_pi.pt"
python "$S" rl "${R[@]}" --weight 0 --horizon 2 --steps 4 --epochs 1 --output "$D/terminal.pt"
python "$S" eval "${E[@]}" --resume "$D/terminal.pt"
```

**验收顺序**

1. 数据导出后，抽查 13 帧窗口中三个对象的投影位置、动作方向和相机朝向；统计成功标签的正负样本数量。训练、验证按示范分开。
2. 在留出数据上检查终局分类器对成功和失败画面的区分能力，同时对照相同动作下 Wan 生成的画面与实测画面。两者会直接影响动作信用。
3. 确认 SFT 策略能在 Square 执行动作并打印成功次数；记录初始水平。若正式评测长期为零，先排查归一化、动作通道、相机输入和任务时限。
4. 确认一次 PPO 更新生成可重新加载的 terminal.pt，回到 Square 后输出 successes=成功数/回合数。保留命令、种子、日志、检查点和峰值显存。

## 三、基线跑通后：验证三个创新点

| 待办 | 操作 | 验收依据 |
| --- | --- | --- |
| 准备 Web 轨迹 | 对视频中的手或夹爪、工件与目标标注或跟踪，按完整视频划分数据。用 web 预训练，再用 robot 在机器人轨迹上适配。 | 在相同的留出机器人轨迹上，比较有无 Web 初始化时两组相对位移的预测误差。 |
| 准备校准对 | 对同一配合关系采集正、负小偏移的两次执行。分别保存观测历史、历史动作、实际执行的 8 条命令及真实终点。用 cache-pairs 从相同输入生成 Wan 终点，再用 calibrate 校准。 | 在留出配对上，对比校准前后冻结 π0.5 的平移响应误差。完整 NPZ 字段及命令见本文开头的源码。 |
| 检验动作信用 | 固定策略，在留出的 Square 状态上比较想象信用和模拟器重复执行估计的成功概率变化，重点检查后续得到补救的动作。 | 记录信用符号一致率、偏离与补救片段的分组结果，以及每个边界的采样次数。模拟器侧的分支评估与统计仍需补充。 |
| 比较最终策略 | 从同一 SFT 检查点出发，运行下表四组配置。 | 统一评测种子、回合数、时限和终局评分器，报告模拟器成功数／总数、跨种子变化、想象步数和 GPU 用时。 |

| 对照组 | 关系模型参数 | 信用权重 |
| --- | --- | --- |
| 终局奖励 PPO | 省略 --relation | --weight 0 |
| 仅改变状态转移 | --relation calibrated.pt | --weight 0 |
| 仅改变动作信用 | 省略 --relation | --weight 0.5 |
| 完整方法 | --relation calibrated.pt | --weight 0.5 |

0.5 是初始实验值。信用分支会增加世界模型调用次数，应同时记录额外计算量。论文的主结果取自各策略在 MimicGen 的闭环成功率；想象轨迹的分类器分数单独报告。真机装配属于后续独立验证，仍需接入现场相机与控制接口、准备对象轨迹和验收标记。
