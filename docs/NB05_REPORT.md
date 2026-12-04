# NB-05 受限进化规划报告

已完成：`evolution/diagnosis/planner.py` 将严格缺陷报告转成有训练预算、种子、并行数和课程白名单的 PPO 方案。`evolution/experiments/search.py` 提供可重复的种子/课程变异接口；`apps/evolution_service/service.py` 调用既有真实 PPO，并将方案写入新候选目录。无电机、Guardian 或正式模型写入接口。

测试：`.venv/bin/python -m unittest discover -s tests -p test_evolver.py -v`，3 项通过，见 `artifacts/reports/nb05/tests.log`。现有 `test_cerebellum_training.py` 验证实际训练、权重变化、导出一致性和父版本不被覆盖；最终全量测试将再次运行。

未完成：Astra 自动诊断与遗传搜索多代效果验证。当前方案选择为确定性白名单策略，不冒充大模型推理。变异接口已测，完整多代搜索未运行。新依赖：无。

下一阶段：由独立 Evaluator 持有固定验收标准，建立 SQLite 模型登记、晋级与回滚；随后运行真实训练闭环。

## Sol Evolver 追加实现

新增 `apps/evolution_service/planner.py`。Evolver 通过独立 Codex 会话选择课程，返回值必须严格保留已批准的训练预算、种子和原始证据；越权修改会被拒绝。增加预算/证据不可改写测试。真实 Sol 规划已选出 contact 课程，第二轮实际训练收集 32,768 个决策并生成新候选 `nb03-20261204T161219Z-f1116532`，正在独立验收，不能提前称为改善或晋级。

## 神经权重重组候选

第二轮 PPO 候选虽然完成全部站立/扰动试验，但因保留集后向扰动倾角退化被拒绝。新增 `evolution/experiments/recombine.py`，以固定 0.2 比例混合挑战者权重和 0.8 比例保留正式模型权重，产生独立的神经网络候选；算法明确标记为 genetic recombination，新增 PPO 决策数为 0，不冒充继续训练。两份父版本保持不变，actor 与保存后的完整 PPO policy 导出一致性受检查。

2 项独立测试通过，原始记录 `artifacts/reports/nb05/recombination-tests.log`；覆盖权重确实等于声明的组合、检查点一致性、非法比例和相同父版本拒绝。此单代重组不代表多代搜索已验收。
