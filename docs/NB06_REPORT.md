# NB-06 独立评估与记忆阶段报告

已完成：`core/evaluator/service.py` 独立持有两组测试种子、100 次 30 秒站立与 25 次扰动的完整性检查、安全淘汰和相对当前版本的回归门槛。训练接口无法传入验收阈值。`core/memory/registry.py` 保存候选副本、文件摘要、SQLite 事件和评估记录；只有通过评估且基线仍匹配的候选可以事务式激活，旧文件不覆盖。支持恢复上一接受版本。

测试：`.venv/bin/python -m unittest discover -s tests -p test_registry_evaluator.py -v`，7 项通过，原始输出 `artifacts/reports/nb06/tests.log`。覆盖安全/性能退化、登记副本、篡改检测、禁止跳过评估、过期基线、拒绝候选和回滚。晋级流程单测使用明确 mock，不作为模型效果证据。真实两组物理评估已完成：现有第三轮模型在 200 次 30 秒站立中全部完成，50 次扰动全部恢复，无 Guardian 停机或跌倒。独立通过后激活版本 3a4cc10c1934452589c471594fb3a1bc，证据位于 artifacts/reports/nb06/10eadfd1b9aa48b7854ee9259b0575e2/decision.json。

局限：只验收平地站立和 55 N 扰动，不含行走、新地形和能耗门槛。隐藏集是 Evaluator 管理的保留集，不是对本机管理员保密的秘密。模块隔离和校验防止正常接口误用；同一 OS 用户仍能改写源代码和 SQLite，不能把它宣传为强安全沙箱。新依赖：无，SQLite 使用 Python 标准库。

新增测试还覆盖真实原始试验完整性、证据篡改以及重新审计后的基线复用。下一阶段：执行真实 PPO 候选闭环，按独立结果接受或拒绝，并验证运行与回滚。
