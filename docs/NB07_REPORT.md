# NB-07 站立版完整软件闭环报告

## 已实现与已验证

- 本机 Codex CLI / GPT-6.2 Sol 已真实生成受限站立目标和基于原始失败证据的缺陷报告。对行走、转身和台阶请求返回 stop。
- 独立 Sol Evolver 已选出有界训练方案。本机 PPO 真实训练，导出 actor、完整检查点与参数清单；没有修改 Guardian、既有固定执行层和正式权重文件。
- 独立 Evaluator 与 SQLite Memory 已运行真实资格测试，现有第三轮模型通过静态 200/200、扰动恢复 50/50，无 Guardian 停机或跌倒，成为注册表正式版本。
- 自然语言两秒站立已执行完成，共 1,000 个物理步。事件、状态 JSONL 和模型校验值均保留。
- 每日调用上限、进程超时、失败降级、文件校验、版本切换、回滚、并发预算和过期基线阻断均有独立测试。

## 测试

`NB01_TEST_VIEWER=1 .venv/bin/python -m unittest discover -s tests -v`

84 项测试全部通过，无跳过，耗时 70.304 秒。原始记录：`artifacts/reports/nb07/tests.log`。包括真实训练导出/重载、固定执行安全回归和桌面 Viewer 打开/关闭。所有新 Python 模块只使用既有依赖或标准库；外部客户端复用 Codex CLI 0.166.0。

## 文件与证据

新增内容主要位于 `apps/brain_service/`、`apps/evolution_service/`、`apps/runtime/`、`core/interfaces/brain.py`、`core/evaluator/`、`core/memory/`、`evolution/diagnosis/`、`evolution/experiments/`、`configs/`、各运行脚本和相应独立测试。模块契约和使用方式见 README、BRAIN_PROTOCOL、MODULE_CONTRACTS、EVOLUTION_PROTOCOL。

- Sol 目标：`artifacts/reports/nb04/codex-sol-live.json`
- Sol 失败分析：`artifacts/reports/brain/434f7975b176487597ce6e9283a068e1/`
- 不支持动作拒绝：`artifacts/reports/nb04/unsupported-task.log`
- 自然语言运行：`artifacts/reports/nb07/sol-task.log`
- 基线独立验收：`artifacts/reports/nb06/10eadfd1b9aa48b7854ee9259b0575e2/decision.json`

## 进化实验状态

两轮各请求 32,760 个 PPO 决策，按完整 rollout 实际收集 32,768 个。第一轮使用本地确定性方案；第二轮使用 Sol 根据真实缺陷报告生成的独立方案。Sol 方案的候选 nb03-20261204T161219Z-f1116532 完成静态 200/200 和扰动恢复 50/50，安全停机 0，但被拒绝晋级：保留集 backward 组平均 RMS 倾角为 0.018542 rad，旧模型为 0.013759 rad，超过旧值乘 1.10 再加 0.001 rad 的固定容差。正式版本保持不变。决定与原始证据见 artifacts/reports/nb07/5e77ec94a8294853802b83b7c8ddbf0b/decision.json。

一次早期物理评估进程在完成前结束，其不完整目录被保留，未产生通过决定、未激活候选；已启动新的完整评估，原事件标注为 interrupted。

## 尚未完成与下一阶段

本轮是站立版软件闭环，不是操作册所有研究目标完成。行走、后退、转向、距离控制、坡地、台阶、能耗门槛、多代进化效果、长期自主调度与真机均未验收。详见 REMAINING_WORK.md。下一阶段应先设计隔离的原地踏步技能和小脑协议，仍保持三层职责和现有安全边界，再开展真实训练与独立地形评估。

随后生成单代神经权重重组候选，明确记录无新增 PPO 决策。独立测试与完整模型评估均已完成，最终接受结果见下节。

第一轮本地方案候选 nb03-20261204T160008Z-db95e96a 的重新评估也已完成并拒绝：fixed/backward 倾角与恢复时间退化、heldout/static 和 heldout/backward 倾角退化。完整决定见 artifacts/reports/nb07/c268443ca997495fae09e50bd54fc0dc/decision.json。原周期以 recovered_after_interruption 标记完成，旧正式模型未被替换。

## 最终接受结果与回滚实测

重组候选 `blend-20261204T163005Z-8ebedd3b` 通过全部固定/保留测试与旧版本回归，登记版本为 `9512440835f446d2ac262c575379e587`。其 actor SHA-256 为 `5e4ce779c261f262e21a26ae1fedc367b39e79e1d9a967b4f5c8f25942295a4b`。静态站立 200/200、扰动恢复 50/50，Guardian 停机与跌倒均为 0。决定见 `artifacts/reports/nb07/432365c5414c49b79fa4277459f9d237/decision.json`。

这不意味着每个指标都更好：重组版在后向扰动上的平均倾角略增，但仍在预先规定的回归容差内；其他若干情形的倾角和恢复时间改善。没有为新候选改写验收门槛。两轮被拒绝的 PPO 候选继续保留，未被冒充为合格正式模型。

实际执行顺序为：新版本站立 30 秒 → 回滚旧版本并站立 30 秒 → 恢复新版本并站立 30 秒。三个任务各完成 15,000 个受保护物理步，运行时 actor 校验值分别匹配所选版本。最终 active 指针恢复为新版本。证据：`artifacts/reports/nb07/rollback-runtime.json` 和对应 episode 记录。

原始第一轮模型的 8 个失败场景也全部由新版本完成复测，见 `artifacts/reports/nb07/historical-replay.json`，重放脚本和日志随报告保留。

最终代码测试为 84 项全部通过；后续仅追加后端来源元数据，并再次通过相关 5 项 Runtime 测试及编译检查。5 个受保护文件与开发前基线一致，6 份候选的 actor/PPO 文件均匹配清单，见 `integrity.json`。版本事件导出为 `registry-events.json`，各模型结果汇总为 `outcomes.json`。

本轮运行的是明确有界的单轮训练、评估及重组命令，没有部署无限循环的自主后台服务。模型迭代有效性的结论仅适用于本报告中的仿真任务和测试集，不能外推为通用运动智能。
