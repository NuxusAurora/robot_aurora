# NB-09 原地踏步与停步的正式仿真入口

本机的 GPT-6.2 Sol 可以将“原地踏步 8 秒，然后停稳”编译为零目标速度的 `step_in_place`。Unitree G1 已在标准及低摩擦 MuJoCo 平地完成这一任务。两次都在第 4,000 个物理步收到计划停步请求，第 5,000 步进入固定停止，再保持双脚着地至第 6,000 步。标准地面的原生 Viewer 完成 751 次同步。[标准平地运行记录](../data/episodes/20261205T053237Z-63264a476c/run.json) · [低摩擦运行记录](../data/episodes/20261205T053306Z-acb83a6553/run.json)

## 版本与独立验收

踏步网络使用 `g1-locomotion-feedback-v3`，停步网络使用 `g1-step-stop-v1`。停步文件内含所配踏步权重的 SHA-256。注册时复制到独立目录，从校验过的字节加载网络；相同的两个文件重复登记得到同一编号。配套版本为 `b662024733c569ffb6c3d08635b5fe09cd16c1e8b6fd1f165e5190d756fcc4b4`。[模型注册表](../core/memory/motion_registry.py)

Evaluator 在注册快照上独立执行标准平地 20 次、低摩擦平地 16 次完整踏步和 72 次踏步转停。首次验收和恢复前复测各通过 108/108，原始物理结果逐字节一致。每次切换和运行都验证决定与逐次证据，检查配套权重、种子覆盖、实际离地、能耗、支撑、速度、漂移与完成时限。SQLite 记录决定和变更基线，事务只允许接受与当前发布基线相符的结果。[首次决定](../artifacts/reports/nb09/step-runtime-VemCdFDO/evaluations/2a9d9a97424b4cbdb962cae775e47e42/decision.json) · [最终决定](../artifacts/reports/nb09/step-runtime-VemCdFDO/final-evaluations/eabb19289a4344009c2198bb730266ab/decision.json) · [首次与最终核验](../artifacts/reports/nb09/step-runtime-VemCdFDO/summary.json)

## 运行时停止与急停

下表中的时刻均为仿真秒。普通停止从请求起使用 80 次神经决策，每次决策相隔 10 个 2 ms 物理步，接着执行 200 个物理步的固定站姿。固定停止捕获姿态前，最后连续 100 ms 须满足双脚接触和静稳条件。急停在物理步边界直接锁存并关闭执行器。运行中的配套权重由共享锁固定，切换和回滚须取得独占锁。[执行代码](../apps/runtime/stepping.py) · [受限目标编译](../apps/runtime/goals.py)

| 真实 Sol 任务和操作 | 接令或观测 | 结果 |
| --- | --- | --- |
| 标准地面踏步 8 秒 | 8.000 秒计划停步 | 10.000 秒进入固定停止，保持至 12.000 秒 |
| 低摩擦地面踏步 8 秒 | 8.000 秒计划停步 | 10.000 秒进入固定停止，保持至 12.000 秒 |
| 标准地面踏步 18 秒，操作员提前普通停止 | 右脚悬空，第 3,201 步接令 | 第 4,201 步进入固定停止，双脚连续着地 2 秒 |
| 低摩擦地面踏步 18 秒，操作员提前普通停止 | 左脚悬空，第 6,251 步接令 | 第 7,251 步进入固定停止，双脚连续着地 2 秒 |
| 两种地面各一次制动期间急停 | 读到第 4,250 步遥测后向对应进程发送 SIGUSR2 | 分别在第 4,250 和 4,252 步锁存，执行器禁用，任务记录为中断 |

外部进程读遥测、发送信号的时间与控制循环取到请求的时间分别记录。上述步数只描述本机仿真。正常停步、提前停止和急停均在同一次物理运行内完成。[六次真实入口验收](../artifacts/reports/nb09/step-runtime-VemCdFDO/live-trials.jsonl) · [标准地面急停](../data/episodes/20261205T053419Z-df0c202924/run.json) · [低摩擦地面急停](../data/episodes/20261205T053439Z-849e896435/run.json)

## 回滚与恢复

回滚首个运动版本后，本机 Brain 将相同的踏步指令降级为 `stop`。显式提交踏步 JSON 返回非零，运行时在创建仿真前拒绝请求。既有正式站立模型 `9512440835f446d2ac262c575379e587` 运行了完整的 15,000 步。重新独立验收后，同一配套模型已恢复为发布序号 2。[回滚记录](../artifacts/reports/nb09/step-runtime-VemCdFDO/rollback.json) · [Brain 降级](../artifacts/reports/nb09/step-runtime-VemCdFDO/rollback-brain.log) · [显式目标拒绝](../artifacts/reports/nb09/step-runtime-VemCdFDO/rollback-rejection.json) · [站立回归](../data/episodes/20261205T053535Z-1f16050360/run.json) · [恢复记录](../artifacts/reports/nb09/step-runtime-VemCdFDO/restored-release.json)

## 本地复测

```bash
.venv/bin/python scripts/run_robot.py "原地踏步 8 秒，然后停稳" --viewer
.venv/bin/python scripts/run_robot.py "原地踏步 8 秒，然后停稳" --surface low-friction
.venv/bin/python scripts/run_task.py configs/step_goal.json
.venv/bin/python scripts/model_registry.py motion-status
NB01_TEST_VIEWER=1 .venv/bin/python -m unittest discover -s tests -v
```

操作员应以终端打印的踏步进程 PID 为目标发送 `SIGUSR1` 或 `SIGUSR2`。每个 `run.json` 包含版本、神经决策步号、动作切换、最终状态和遥测文件校验值。该阶段复用项目已有依赖。为复现 NB-08 按源码 SHA-256 冻结的历史诊断，两个演进过的源文件在归档中保留了原始字节，可在独立工作副本中还原。[NB-08 冻结源文件](../artifacts/reports/nb09/step-runtime-VemCdFDO/nb08-frozen-sources.zip) · [项目回归](../artifacts/reports/nb09/step-runtime-VemCdFDO/final-regression.log)
