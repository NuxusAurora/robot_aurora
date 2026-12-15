# NB-13 加快步频并减小摆胯

G1 在 MuJoCo 标准平地上走完十步的实测速度提高了 13.9%。骨盆水平扭转减小了 68.4%，全程左右摆幅减小了 26.3%。新旧模型在相同条件下各走 24 次。新版每次均完成十次交替落脚，最后双脚连续停稳 2 秒，Guardian 停机 0 次。[逐物理步校验结果](../artifacts/reports/nb13/summary.json)

| 24 组十步仿真的均值 | NB-12 | NB-13 |
| --- | ---: | ---: |
| 第一次至第十次落脚之间的骨盆前进速度 | 0.0991 m/s | 0.1129 m/s |
| 相邻两次实际落脚间隔 | 1.593 s | 1.389 s |
| 步频 | 37.66 步/分钟 | 43.19 步/分钟 |
| 骨盆水平扭转角度范围 | 1.54° | 0.49° |
| 骨盆左右倾斜角度范围 | 0.90° | 0.30° |
| 骨盆前后倾斜角度范围 | 2.04° | 1.73° |
| 全程骨盆左右摆幅 | 23.80 cm | 17.54 cm |
| 第三至第八步的骨盆左右摆幅 | 22.75 cm | 10.84 cm |
| 落脚时摆动脚领先支撑脚的距离 | 16.00 cm | 16.24 cm |

角度和摆幅取最大值与最小值之差，再对各次行走求平均。全程包含从原站姿开始的重心转移和最后收步。骨盆的横向位置以固定地面为参照。速度取九个落脚间隔内的骨盆实际前移量除以相应的仿真时间。录像的两侧使用同一视角和原速时钟，右侧走完并停稳后标记定格。[两次录像回放的原始记录](../artifacts/reports/nb13/demo-r1/run.json)

另在水平初姿、左右脚各起步一次时记录了髋关节本身的转角。两条腿的髋关节水平旋转范围从 10.98–11.11° 降到 5.22–8.93°，侧向转角范围从 20.58–20.74° 降到 13.57–19.52°。向前迈步用到的髋屈伸范围分别为 25.30–27.33° 和 25.40–27.79°。这些数值反映大腿相对骨盆的关节运动。[逐关节结果与原始样本](../artifacts/reports/nb13/hip-joints/results.json)

## 调整与训练

示范从原站姿起步。每只脚在自己第一次摆动时将目标落点向内收 6 厘米，之后按收窄的脚距交替迈步。离线示范同时调整与支撑脚对应的横向重心轨迹。每步的神经决策数从 80 降到 70，每次决策仍间隔 20 毫秒。新小脑学习了骨盆航向角和角速度的反馈修正。[最终示范参数](../artifacts/reports/nb13/profile-r1.json) · [训练源码](../evolution/training/brisk_gait.py)

第一组八个短程试验都完成了四次落脚，但收步时未满足连续静稳条件。一次诊断中，骨盆偏航角速度在双脚着地后仍达到 0.289 rad/s，最后 50 个物理步只有 20 个满足静稳条件。降低角速度反馈增益、调整末步落点与重心转移后，同一诊断的 50 步全部达标，六步示范从左右脚起步也均通过原有物理判据。向内收 6.4 厘米的一组参考超出神经修正范围，训练采用通过检查的 6 厘米配置。[第一组试验](../artifacts/reports/nb13/development-1.jsonl) · [收步诊断](../artifacts/reports/nb13/stop-diagnosis.json) · [收步调整](../artifacts/reports/nb13/development-2.jsonl) · [六步示范筛选](../artifacts/reports/nb13/development-3.jsonl)

训练使用四步和六步、两种起步脚的四段成功示范，共 2,020 帧实测状态与动作。每帧另有理想状态和受扰状态的标签。训练先拟合传感器反馈权重，再拟合各相位的径向基函数权重。运行时加载冻结的 PyTorch 网络，根据相位和十项身体观测生成有界修正。四次带独立初始倾角的短程神经回放均通过。[示范清单](../artifacts/reports/nb13/samples-r1/samples.json) · [训练清单与权重摘要](../evolution/candidates/nb13-brisk-r1/training.json) · [短程回放](../artifacts/reports/nb13/development-model-r1.json)

## 独立验收

验收条件在拟合前固定。每个初态均要求前进速度比 NB-12 至少高 10%，骨盆水平扭转和左右摆幅各至少低 15%。骨盆左右与前后倾斜角的全程范围最多可增加 0.15°。同时检查每步接触、腾空、步幅误差、支撑脚滑移、能耗、实际落脚间隔和安静停止。每次行走从首个活动物理步到最后一个活动物理步，以 2 毫秒间隔保存骨盆四元数和横向位置。[训练前冻结的判据与初态](../artifacts/reports/nb13/policy.json) · [配对评估实现](../core/evaluator/brisk_gait.py)

主验收使用八个初态，各由左右脚起步，通过 16/16 组。冻结后用另外四个新初态复核，通过 8/8 组。24 组逐组比较，速度增幅为 13.8–14.1%，水平扭转降幅为 67.4–69.2%，左右摆幅降幅为 25.7–26.9%。新小脑的 240 次落脚领先距离为 15.90–16.31 厘米。旧版的冻结权重、原验收记录及受保护文件也通过历史校验。[主验收](../artifacts/reports/nb13/primary-26f1a24fcfcd/decision.json) · [新初态复核](../artifacts/reports/nb13/confirmation-44ad2fffadb0/decision.json) · [NB-12 审计](../artifacts/reports/nb13/nb12-audit.json)

全量 196 项测试通过，包含本阶段新增的 10 项。测试覆盖新传感器对动作的影响、无效时钟、从物理示范重建训练数据、重训权重逐字节一致、缺失轨迹、单项未达标的拒绝决定及正常回放。原生 Viewer 另完成一次右脚起步的配对回放。[全量测试输出](../artifacts/reports/nb13/tests.log) · [Viewer 回放](../artifacts/reports/nb13/replay-9efc683179eb/decision.json)

## 回放与复测

该候选通过的范围是 MuJoCo 标准平地、16 厘米目标步长、十步后停稳。自然语言任务仍通过注册表选择已登记的 7 厘米或 8 厘米版本。训练和运行复用项目锁定的依赖。对比录像使用本机已有的 FFmpeg 6.1.1 编码，中文图注使用系统字体包 `fonts-noto-cjk`（`1:20230817+repack1-3`）。

```bash
.venv/bin/python scripts/evaluate_brisk_gait.py evolution/candidates/nb13-brisk-r1 --viewer
.venv/bin/python scripts/evaluate_brisk_gait.py evolution/candidates/nb13-brisk-r1 --replay --first left
.venv/bin/python scripts/evaluate_brisk_gait.py evolution/candidates/nb13-brisk-r1 --workers 4
.venv/bin/python scripts/evaluate_brisk_gait.py evolution/candidates/nb13-brisk-r1 --confirmation --workers 4
.venv/bin/python artifacts/reports/nb13/verify.py
NB01_TEST_VIEWER=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
```

用已归档样本重训时，给出一个新候选目录。也可指定已有的示范参数和新的样本目录，从短程物理轨迹开始重建。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/train_brisk_gait.py /tmp/nb13-retrained --samples artifacts/reports/nb13/samples-r1
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/train_brisk_gait.py /tmp/nb13-rebuilt --samples /tmp/nb13-samples --collect-profile artifacts/reports/nb13/profile-r1.json
```
