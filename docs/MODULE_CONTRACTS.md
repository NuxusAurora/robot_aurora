# 模块契约

| 模块 | 输入 | 输出 | 权限边界 |
| --- | --- | --- | --- |
| Brain | `BrainRequest`：自然语言、RobotState、实验摘要 | `BrainReply`：Goal、可选 DefectReport | 无电机、权重或训练执行接口 |
| Runtime 目标编译 | Goal | 固定 SpinalCommand 或已验收的 step_in_place MotionCommand | 目标及有效期由 Runtime 编译，运动任务锁定配套快照 |
| 小脑 | 站立、踏步或停步的专属观测 | 站立时四个有界踝关节偏移，踏步与停步时十二个有界腿部偏移 | 协议隔离的 PyTorch actor，本地仿真 50 Hz |
| 脊髓/Guardian | 固定指令、原始反馈、神经修正 | 检查后的仿真步或锁存停机 | 原有 500 Hz 控制及安全边界未修改 |
| Evolver | DefectReport、外部给定的训练预算 | TrainingPlan、独立候选 | 只选受支持课程；不接受安全阈值、代码或电机指令 |
| Evaluator | 注册的候选和当前正式版本 | 带原始证据的通过/拒绝决定 | 自己持有测试集、完整性检查和回归门槛 |
| Memory | 模型版本、评估和事件 | 可追溯历史、active 指针 | 只有已通过且基线匹配的评估可以激活；可回滚 |
| Cognition Budget | 模型名、调用尝试 | UTC 日调用次数和 token 统计 | Brain 与 Evolver 共享记录，项目默认每日不限次，失败也计数 |

所有进入动作和训练流程的业务数据都经严格 Pydantic 校验，额外字段被拒绝。JSON 数组经 `model_validate_json` 转为协议元组。持久化的原始 trial 记录还须经 Evaluator 完整性与物理指标校验。

Codex CLI 0.166.0 是复用的外部推理客户端，不是新安装的 Python 依赖。其读写权限、工具开关、模型和超时由传输层显式设置。Brain/Evolver 分开调用，不共享推理会话；默认配置为用户指定的 GPT-6.2 Sol。
