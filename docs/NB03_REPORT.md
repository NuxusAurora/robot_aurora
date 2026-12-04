# NB-03 神经网络小脑训练与平衡试验

2026-12-04，本机 Ubuntu、Python 3.11.16、Unitree G1 和 MuJoCo 4.1.0。起始提交为 `e58c281`。本阶段的交付物是用于仿真实验的候选权重、独立推理接口、Gymnasium 环境、PPO 训练流程和逐种子评测记录。

**第四步通过本轮仿真验收。** 第三轮候选在预留的 100 个初态全部站满 30 秒，保护停机和跌倒均为 0 次。25 次受推试验全部恢复，同条件的零修正对照恢复 20 次。前两轮的 8 个历史静态故障也全部通过复测。52 项自动测试通过。权重保存在实验候选目录。[第三轮验收汇总](../artifacts/reports/nb03/trials-20261204T153349Z-3cf8dd8d/summary.json) · [历史故障复测](../artifacts/reports/nb03/contact-regression.json) · [测试日志](../artifacts/reports/nb03/tests.log)

## 实验方法

actor 和 critic 各使用两层 48 单元的 Tanh 网络。actor 接收 92 个输入，以 50 Hz 输出左右踝关节俯仰和侧倾的四个相对角度。确定性推理使用训练策略的均值，经与训练端相同的边界映射输出 ±0.04 rad 以内的修正。脊髓负责固定动作、关键帧和目标变化率，MuJoCo 执行模型原有的位置伺服。Guardian 在 500 Hz 物理循环的执行器写入前独立检查所有目标。[输入输出协议](../core/cerebellum/protocol.py) · [网络](../core/cerebellum/policy.py) · [固定技能](../core/spinal_cord/standing.py)

每对试验复用同一种子，分别启用候选 actor 以及四轴全零的偏移。两组共用初始骨盆侧倾和俯仰（各自均匀分布在 ±0.035 rad）、0 至 8 mm 的随机抬高量，以及归一化连续观测上标准差为 0.005 的高斯噪声。安全检查读取真实状态。独立测试核对了零修正与原固定站姿的物理输出逐值一致。[环境](../evolution/training/standing_env.py) · [配对试验](../evolution/training/standing_trials.py) · [对照验证](../tests/test_cerebellum.py)

- **静态站立**。每个种子要求完成 15,000 个受检物理步，即 30 个仿真秒。每步检查骨盆高度至少为 0.70 m、倾角至多为 15°。跌倒或保护停机都计为失败。综合判定要求 100 次中至少 95 次站满，且候选组保护停机次数为零。
- **动态平衡**。在 4 秒试验开始后 0.6 秒，对骨盆施加 55 N 水平外力并持续 0.14 秒。前、后、左、右和种子决定的随机方位各做 5 对。撤力后，首次连续 0.2 秒满足骨盆倾角至多 1°、水平角速度至多 0.08 rad/s 的窗口起点定义为恢复时刻。恢复时间从撤力算起。中位数只用有恢复记录的试验计算，未恢复数单独计入分母。

## 第一轮训练与验收

标准 PPO 用种子 17 采集了 32,768 次策略决策，完成 768 个优化轮次。actor 初末权重的 L2 距离为 4.093，导出的独立 actor 与 SB3 确定性策略在回放样本上的最大绝对输出误差为 0。单进程 CPU 训练与导出共用时 142 秒。[训练清单](../evolution/candidates/nb03-20261204T151337Z-468c2366/training.json) · [优化记录](../evolution/candidates/nb03-20261204T151337Z-468c2366/progress.csv)

种子 10000 至 10099 的静态试验中，候选完成 95/100，5 次因踝俯仰速度越限被 Guardian 停机。零修正完成 99/100，保护停机 1 次。该候选未通过静态综合判定。动态试验中候选恢复 22/25，零修正恢复 17/25。向后扰动中候选触发跌倒判据 3/5，零修正触发 5/5。[首轮汇总](../artifacts/reports/nb03/trials-20261204T151711Z-2adfe875/summary.json) · [逐种子原始结果](../artifacts/reports/nb03/trials-20261204T151711Z-2adfe875/trials.jsonl)

在另一组开发种子 30000 至 30255 上，单独检查最初 0.2 仿真秒，复现了 6 次候选保护停机和 3 次零修正保护停机。因此第二轮训练增加了落脚样本并在训练奖励中惩罚高关节速度。附加短回合使用随机训练初态、最多 14 次策略决策、±0.04 rad 初始角和 4 至 9 mm 抬高量。完整回合继续训练站立和扰动恢复。验收仍使用上述配对条件。

## 第二轮训练与故障复测

种子 271 的 PPO 从头训练，使用 4 个并行环境采集 65,536 次策略决策，完成 1,536 个优化轮次。actor 权重 L2 变化量为 5.084，导出回放最大绝对误差为 0。训练与导出共用时 146 秒。独立的普通仿真入口运行该候选 500 个物理步，实际推理 50 次，最大请求偏移为 0.01564 rad。[训练清单](../evolution/candidates/nb03-20261204T152055Z-4ff28dbe/training.json) · [部署权重](../evolution/candidates/nb03-20261204T152055Z-4ff28dbe/actor.pt) · [运行记录](../data/episodes/20261204T152408Z-e2cbce3ad1/run.json)

单独重跑首轮全部 5 个保护停机初态，第二轮候选在 10037 和 10096 站满 30 秒，在 10025、10045、10046 仍触发右踝俯仰速度保护。该组是针对历史故障的复测，与新种子的总体成功率分开统计。[5 组故障复测](../artifacts/reports/nb03/landing-regression.json)

第二轮使用新静态种子 50000 至 50099。候选完成 97/100，3 次踝关节速度保护停机。零修正完成 98/100，2 次保护停机。动态种子 60000 至 60004 的 25 对试验中，候选恢复 22/25，零修正恢复 17/25。向后扰动的恢复数分别为 3/5 和 0/5。[第二轮汇总](../artifacts/reports/nb03/trials-20261204T152334Z-9bbb2e49/summary.json) · [逐种子记录](../artifacts/reports/nb03/trials-20261204T152334Z-9bbb2e49/trials.jsonl)

## 接触阶段继续训练

第三轮从第二轮完整 PPO 检查点初始化新的候选，使用新的优化器和种子 1987。训练中 90% 的回合集中在前 7 次决策（0.14 秒），定向采样有俯仰及抬高量的初态。前 7 次决策的奖励惩罚实际关节速度峰值、指令跳变和左右踝的动作差异。其余完整回合继续覆盖站立及外力扰动。部署仍使用同一 92 输入、4 输出神经网络和同一动作边界。第三轮预留静态种子 90000 至 90099、动态种子 100000 至 100004，并另行复测前两轮的全部静态故障。

6 个并行环境在 CPU 上采集了 128,520 次决策，完成 3,060 个优化轮次，用时 214 秒。actor 相对父候选的权重 L2 距离为 4.611。独立推理与 SB3 确定性输出在导出核对样本上的最大绝对误差为 0。每轮采集 252 个样本，优化时分成三个 64 样本批和一个 60 样本批。[训练清单](../evolution/candidates/nb03-20261204T152921Z-c6eb03ec/training.json) · [训练曲线数据](../evolution/candidates/nb03-20261204T152921Z-c6eb03ec/progress.csv) · [部署权重](../evolution/candidates/nb03-20261204T152921Z-c6eb03ec/actor.pt)

用日常仿真入口加载第三轮权重，运行了 500 个物理步，实际推理 50 次。最大请求偏移为 0.00803 rad，MuJoCo 的全部警告计数为零。运行记录中的 actor 与训练清单的 SHA-256 一致，11 帧遥测的校验值也已核对。[运行记录](../data/episodes/20261204T153401Z-fcce4a0a7a/run.json) · [遥测](../data/episodes/20261204T153401Z-fcce4a0a7a/states.jsonl)

前两轮全部 8 个静态故障种子在第三轮均站满 30 秒，各完成 15,000 个受检物理步。配对的零修正在其中 6 个初态站满，在 10046 和 50055 触发右踝俯仰速度保护。存档含筛选条件、两份来源文件的 SHA-256 及每个种子的原始结果。这 8 对单列为历史故障复测。[历史故障复测](../artifacts/reports/nb03/contact-regression.json)

## 第三轮预留种子验收

100 对静态试验中，候选 100 次完成，合计 1,500,000 个受检物理步。最低骨盆高度为 0.78946 m，最大倾角为 2.75°，最大请求修正为 0.040 rad。零修正对照完成 99 次，种子 90000 触发右踝俯仰速度保护。两组静态跌倒数均为 0。候选达到预先规定的成功率和零保护停机两项条件。[验收汇总](../artifacts/reports/nb03/trials-20261204T153349Z-3cf8dd8d/summary.json) · [逐种子记录](../artifacts/reports/nb03/trials-20261204T153349Z-3cf8dd8d/trials.jsonl)

动态试验在每个方向复用同一组 5 个新种子。表中的秒数为恢复试验的中位数。0.000 秒表示撤力后立即进入了持续 0.2 秒的稳定窗口。

| 推力方向 | 候选恢复 | 对照恢复 | 候选恢复时间（秒） | 对照恢复时间（秒） | 跌倒次数（候选 / 对照） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 前 | 5/5 | 5/5 | 0.538 | 2.744 | 0 / 0 |
| 后 | 5/5 | 0/5 | 1.040 | 无恢复 | 0 / 5 |
| 左 | 5/5 | 5/5 | 0.126 | 0.000 | 0 / 0 |
| 右 | 5/5 | 5/5 | 0.536 | 0.000 | 0 / 0 |
| 随机 | 5/5 | 5/5 | 0.550 | 1.908 | 0 / 0 |

第三轮候选的 25 次扰动试验均恢复且站到回合结束。对照的 5 次跌倒都出现在向后推的试验中。向左和向右推时，对照更早进入稳定窗口。两组的动态保护停机数均为 0。三轮使用不同验收种子，效果比较以各轮的同种子对照为准。[逐种子记录](../artifacts/reports/nb03/trials-20261204T153349Z-3cf8dd8d/trials.jsonl) · [分方向恢复次数图](../artifacts/reports/nb03/trials-20261204T153349Z-3cf8dd8d/recovery-by-direction.html)

**适用范围。** 本轮覆盖固定 G1 模型的平地站立、给定范围的初态和观测噪声，以及一次 55 N 水平推力。每个推力方向只有 5 对样本。实机、行走和其他地形的表现仍待验证。第三轮权重保留为隔离候选。后续按操作册可进入第五步的 Brain 服务接入，模型晋级须经独立 Evaluator。[项目操作册](../CODEX_MANUAL.md)

## 运行与复核

在项目根目录执行以下命令，可核验第三轮存档、使用同一组种子重做配对试验，以及复现三轮训练。训练和试验各自写入新目录。

三轮共 375 对验收记录均已回读，核对了候选与检查点的 SHA-256、逐种子记录的完整性、受检步数、动作界限和汇总判定。两份历史故障复测中的 13 次零修正回放也与各自的原始对照逐字段一致。[审计脚本](../tests/audit_cerebellum.py)

```bash
uv sync --frozen --no-build --python 3.11
candidate=evolution/candidates/nb03-20261204T152921Z-c6eb03ec
.venv/bin/python tests/audit_cerebellum.py "$candidate" artifacts/reports/nb03/trials-20261204T153349Z-3cf8dd8d
.venv/bin/python scripts/evaluate_cerebellum.py "$candidate/actor.pt" --workers 8 --seed-base 90000
.venv/bin/python scripts/run_simulation.py --actor "$candidate/actor.pt" --steps 500 --log-every 50
.venv/bin/python scripts/train_cerebellum.py --timesteps 32768 --seed 17
.venv/bin/python scripts/train_cerebellum.py --curriculum landing --envs 4 --timesteps 65536 --seed 271
.venv/bin/python scripts/train_cerebellum.py --curriculum contact --envs 6 --timesteps 128520 --seed 1987 \
  --initialize-from evolution/candidates/nb03-20261204T152055Z-4ff28dbe/ppo.zip
NB01_TEST_VIEWER=1 .venv/bin/python -m unittest discover -s tests -v
uv lock --check --offline
uv pip check --python .venv/bin/python
```

初代候选在原生 Viewer 中通过正常仿真入口运行了 500 个物理步，触发 50 次神经推理，最大请求偏移为 0.02808 rad，全部引擎警告为零。[运行记录](../data/episodes/20261204T151806Z-a9b614af51/run.json) · [遥测](../data/episodes/20261204T151806Z-a9b614af51/states.jsonl)

完整回归共 52 项，含三次真实桌面 Viewer 启闭，全部通过。测试覆盖 Gymnasium 官方接口检查、真实 PPO 更新、从父检查点继续训练、候选隔离、动作边界、故障否决及逐种子报告校验。在单独的 Python 进程中，仅加载 actor 就能生成与训练环境一致的修正。Gymnasium 检查器对无限观测空间的上下界各给出一次提示，协议对每个实际输入执行有限数检查。另复跑了 NB-01 的固定站姿及落地实验，除实验编号外，全部 652 帧遥测逐字段一致。[完整测试日志](../artifacts/reports/nb03/tests.log) · [独立推理与协议测试](../tests/test_cerebellum.py) · [训练及回读测试](../tests/test_cerebellum_training.py)

## 依赖与文件

新增直接依赖为 PyTorch 2.15.0（本机为官方 `2.15.0+cpu` 轮子，用于网络、自动微分和推理）、Gymnasium 1.4.0（环境、空间与种子）和 Stable-Baselines3 2.9.2（PPO Actor-Critic）。SB3 的发布元数据支持 Python ≥3.10、Gymnasium ≥0.29.1 且 <2、NumPy ≥1.20 且 <3、PyTorch ≥2.8 且 <3。小网络与 CPU 物理引擎在同机运行。[SB3 发布元数据](https://pypi.org/pypi/stable-baselines3/2.9.2/json) · [Gymnasium 发布元数据](https://pypi.org/pypi/gymnasium/1.4.0/json) · [官方 PyTorch CPU 轮子](https://download.pytorch.org/whl/cpu/torch/)

| 新增间接依赖及锁定版本 | 用途 |
| --- | --- |
| cloudpickle 3.1.3、Farama-Notifications 0.0.6 | 训练环境工厂序列化及 Gymnasium 的上游通知依赖 |
| filelock 4.3.2、fsspec 2026.9.0、setuptools 84.2.1 | PyTorch 的文件锁、文件系统抽象和打包支持 |
| SymPy 1.14.0、mpmath 1.3.0、NetworkX 3.6.1 | PyTorch 使用的符号数学、数值和图计算依赖 |
| Jinja2 3.1.6、MarkupSafe 3.0.4 | PyTorch 模板与转义依赖 |

报告的交互图使用 Visualize Charts 1.2.3 展示配对计数。上表和原始 JSON 均可离线查阅。

变更涉及[小脑协议与独立推理](../core/cerebellum/)、[固定站姿技能](../core/spinal_cord/standing.py)、[仿真接入](../simulation/mujoco_env.py)、[训练及配对评测](../evolution/training/)、[命令行入口](../scripts/)、[依赖声明](../pyproject.toml)、[锁文件](../uv.lock)、运行说明、架构、安全文档以及独立测试。训练写入隔离候选目录，验收数据和实际部署记录分别保存在报告目录与实验目录。
