# MimicGen Square 动作信用分配：实现进度与服务器实验清单

截至 2026-12-03，研究分支已具备从仿真数据导出、策略训练到仿真评测的代码入口。下一项里程碑是在 GPU 上加载完整 π0.5 和 Wan2.2-TI2V-5B 权重，完成一次想象轨迹生成、PPO 更新和策略回读评测。当前尚无端到端成功率或相对基线的提升结果。[对应源码](./square_object_credit.py)

## 服务器 Codex 执行清单

在 `Brown-yang/RLinf` 的 `object-credit-square` 分支执行。复用服务器已有环境、数据集和检查点。第二节给出基线的完整命令，第三节列出实验配置，第四节说明如何准备 Web 轨迹。每完成一项，在本次运行目录的 `RUN_REPORT.md` 记录命令、结果和产物路径。

### 第一轮 · 用完整模型跑通一次 GPU 闭环

- [ ] **确认代码与资产。** 检查 `git status`、远端和当前分支，保留本地修改。可快进时执行 `git pull --ff-only origin object-credit-square`。记录提交 SHA、GPU 型号、显存以及 Square_D0、π0.5（含 tokenizer）、Wan2.2-TI2V-5B 和 WoVR+ 源码的实际路径。为本次运行创建独立输出目录。
- [ ] **检查仿真输入。** 运行 `smoke → export → stats`。按整条示范划分训练集和留出集，仅用训练集计算归一化统计。抽查窗口中夹爪、方形螺母和目标柱的投影与七维动作是否对应，记录成功和未成功帧数。
- [ ] **准备策略、世界模型和终局评分器。** 执行 `sft`、`wan` 和 `reward`，或回读已适配 Square 的兼容检查点并记录来源。检查留出样本的终局评分，以及同一动作下生成画面和仿真记录的差异。
- [ ] **执行 PPO 并回到 Square。** 先用 `eval` 评测 SFT 策略，再按第二节执行 `rl --weight 0 --horizon 2 --steps 4 --epochs 1`。确认完整 π0.5 和 Wan 参与推演、至少一个可训练策略参数发生变化，并保存 `terminal.pt`。回读该文件，用相同种子和时限在 Square 执行两回合。

**首次汇报**应给出提交 SHA、PPO 更新日志、检查点路径、峰值显存，以及 SFT 和更新后策略各自的 `successes=成功数/总回合数`。两回合用于验证加载、执行和计数。若结果为零，仍如实记录；正式比较前用足够的任务时限和更多回合确认 SFT 起点。

### 第二轮 · 接入三个研究模块并复现完整方法

- [ ] **Web 相对运动预训练。** 有已复核的跟踪轨迹时直接运行 `web`；只有视频时，按第四节复核对象点并运行 `track`。按原始录像划分数据，训练得到 `web.pt`。
- [ ] **对象中心状态转移。** 用 `robot --relation web.pt` 在 Square 动作轨迹上适配，保存 `relation.pt`。在相同的留出轨迹上比较有无 Web 初始化时，工件相对夹爪、工件相对目标柱的位移误差。
- [ ] **冻结 VLA 的纠偏响应校准。** 按源码中的 `pairs` 字段核对配对执行的观测历史、命令、实测末帧和对象坐标。若现有 Square 示范缺少这些配对，在仿真中补采并按执行划分训练与留出样本。运行 `cache-pairs → calibrate`，保存 `calibrated.pt`，报告校准前后冻结 π0.5 在留出配对上的下一动作块平均平移响应误差。
- [ ] **完整策略更新。** 回到第一轮的同一 SFT 起点，运行 `rl --relation calibrated.pt --weight 0.5`，记录推演时限、生成步数和每个边界的采样次数。保存 `credit.pt`、一段想象轨迹和逐动作块边界估值及相邻差值；如缺少轨迹输出，补最小日志。回读策略，在与基线相同的 Square 设置下评测。

### 第三轮 · 验证动作信用并开展正式对照

- [ ] **先验证动作信用的方向。** 在留出轨迹中选取先出现偏差、随后补救成功的片段，保存可恢复的动作块边界状态。冻结策略，从各边界按原任务的剩余时限重复续跑，以仿真成功频率估计边界价值。将相邻边界的估值变化与想象信用逐块比较，分别报告偏差动作和补救动作的符号一致率、样本量及估计不确定性。模拟器分支续跑与统计是待补实现，完成后记录代码版本。
- [ ] **再比较最终策略。** 按第三节运行终局奖励 PPO、仅对象转移、仅动作信用和完整方法四组。统一 SFT 起点、评分器、数据、更新次数、任务时限和评测种子；逐组记录仿真成功数／总回合数、跨种子结果、世界模型调用次数及 GPU 用时。

**交付记录**分列首次 GPU 闭环、完整方法和正式实验的状态。若某步失败，附失败命令、首个相关错误、尝试过的修复和可续跑的最近检查点。

## 一、已经实现到哪一步

| 环节 | 当前实现 | 已经验证的范围 |
| --- | --- | --- |
| Square 仿真与数据导出 | 在 MimicGen 的方形螺母套柱任务中重放示范，导出固定相机画面、七维动作、夹爪／工件／目标柱的二维坐标和成功标记。 | 已实际执行并重放一段仿真动作，导出 13 帧、12 条相邻帧间命令，并用该窗口更新了一次对象关系小模型。 |
| Web 预训练与对象中心转移 | 用无动作标注的对象轨迹预训练相对运动，再用机器人命令预测工件相对夹爪、相对目标的位移。预测结果修正 Wan 生成的画面，供策略选择下一步动作。 | Assembly101 公开样片已完成跟踪和一次预训练。下文列出了新增的定向选片和多关键点验证，规模化预训练待做。 |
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

## 四、选择与装配任务相关的视频

优先提取长条搭接或对孔、杆销靠近孔口，以及偏差之后重新安装同一部件的片段。先按标注生成候选清单，再看原片复核。MECCANO 和 IKEA ASM 的媒体需要从各自项目取得。按数据集原始帧率保存录像及帧序号。CoTracker3 的安装、固定版本、离线权重和 Assembly101 演示命令见[数据准备脚本](./prepare_square_web.py)。

在仓库根目录运行以下命令。MECCANO 的五列 CSV 依次为录像、动作编号、动作名、起始帧和末帧。先用一段录像核对首张标注图对应视频的哪一帧，然后指定 `--frame-origin 0` 或 `1`。示例按 1 起算。文件名与录像编号不同时，可改 `--video-template`。IKEA 入口使用发布版数据库、indexing_files 和已编码的 scan_video.avi，采用官方跨环境划分与指定视角。

```bash
P=examples/embodiment/prepare_square_web.py
S=examples/embodiment/square_object_credit.py
python "$P" meccano --root data/meccano/rgb --annotations data/meccano/train.csv \
  --split train --frame-origin 1 --video-template '{recording}.mp4' --output web/meccano.json
python "$P" ikea --root data/ikea --camera dev3 --output web/ikea.json
```

对于纠偏候选，以下命令只需要一个约 33 KB 的公开标注包即可建立索引。它取同一录像、同一部件的错误安装事件和之后的安装事件，在两个事件附近分别取片段，用 pair_id 保留配对。可用原始录像回看两个时间点之间的完整过程。标注给出部件状态变化；具体哪个机器人动作应获得多少信用，需在后续闭环实验中测量。

```bash
mkdir -p web
curl -fL https://raw.githubusercontent.com/TimSchoonbeek/PSR-annotations/b75a230f61f7cd2575fcf6f171bbb320b73c41be/MECCANO_PSR_Annotations.zip -o web/psr.zip
python "$P" meccano-psr --root data/meccano/rgb --annotations web/psr.zip \
  --frame-origin 1 --output web/corrections.json
python "$P" inspect --manifest web/corrections.json --index 0 --output web/preview-0
```

从候选清单复制一份 reviewed.json，保存在同一目录。查看原片和 inspect 输出的首、中、末帧，在首张图上填写 points 中各点的像素坐标。选择合适的 layout 并把通过复核的记录设为 `"review_status": "accepted"`。持续遮挡、场景切换或无法确定对应目标时用 rejected。复核纠偏时同时查看同一 pair_id 的两个事件。所有视角和同一原始录像的片段共用 source_id 和 split。合并不同索引时先统一录像名、路径和划分；正式训练仅读取 train 目录。

| layout | 首帧标点 | 预训练信号 |
| --- | --- | --- |
| roles | hand、part、target | 工件相对手和目标的位置，兼容原三点样本 |
| bar | hand、part_a、part_b、target_a、target_b | 两件构件各取沿长轴的两个固定点，预测两组对应点的相对运动和它们的差。端部被挡时可沿同一工件选两个可辨认且相距较远的标记 |
| pin | hand、tip、shaft、hole | 记录杆端、杆身标记和孔口可见的固定标记，监督杆端相对孔口的位置以及杆轴在图像平面中的变化 |

```bash
python "$P" track --manifest web/reviewed.json --checkpoint web-assets/scaled_offline.pth \
  --device cpu --output web/tracked
python "$S" web --data web/tracked/train --device cpu --output web.pt
```

检查 tracked/review 的叠加图及 report.json 中各点的可见帧数。两种多点布局增加 Web 预训练监督，共享原来的关系网络；机器人端仍使用三角色输入。当前输出表示图像平面中的运动，单目遮挡下的插入深度仍需要独立观测。实际验证包括公开 PSR 标注的 17 对候选，以及同一段真机录像中搭接、杆端接近孔口各 7 个六帧窗口的 CPU 拟合。两个窗口组用于验证数据接口，正式评测需另按独立录像留出。

数据来源见 [MECCANO](https://iplab.dmi.unict.it/MECCANO/)、[MECCANO PSR 标注](https://github.com/TimSchoonbeek/PSR-annotations)、[IKEA ASM](https://ikeaasm.github.io/) 和 [Assembly101](https://assembly-101.github.io/)。
