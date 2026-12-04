# NB-04 Brain 隔离服务阶段报告

已完成：Pydantic 目标与缺陷协议、统一状态输入、HTTPS JSON 适配器、配置模型、断网降级、固定技能编译器和独立 CLI。新增文件位于 `apps/brain_service/service.py`、`apps/runtime/goals.py`、`core/interfaces/brain.py`、`scripts/plan_task.py`、`.env.example` 和 `tests/test_brain.py`。

测试：`.venv/bin/python -m unittest discover -s tests -p test_brain.py -v`。6 项通过，原始记录 `artifacts/reports/nb04/tests.log`。覆盖合法输出、超时、敏感错误脱敏、非法运动与电机字段、超长/错误响应、明文与重定向拒绝、实例绕过校验。

未完成：真实 Astra 联调。没有可用的 endpoint、model、API key 配置，不伪造在线成功结果。没有新增依赖。Guardian、固定执行层与现有训练模型均未修改。

下一阶段：建立受限训练规划和独立评估、模型记忆；本阶段协议可供离线闭环使用，但真实认知验收仍未通过。

## Sol 接入追加验收

用户随后批准使用本机 Codex 的 GPT-6.2 Sol。新增 `codex_backend.py`、`factory.py`、`configs/brain.json`、调用预算模块和自然语言入口。复用已安装的 Codex CLI 0.166.0 与已有 ChatGPT 登录，没有新增 Python 依赖或复制凭据。

真实 Sol 已完成两秒站立目标规划和针对 8 次真实 actor 故障的缺陷分析；证据引用通过原始 SHA-256 检查。`artifacts/reports/nb04/codex-sol-live.json`、`artifacts/reports/brain/434f7975b176487597ce6e9283a068e1/` 和 `artifacts/reports/nb07/sol-task.log` 保存证据。原 HTTP 适配器仍未接入真实 endpoint，不把两条传输路径混为同一次验收。

Codex 单元测试新增覆盖配置、结构化 Schema、只读工具限制、进程组超时终止、缺失 CLI 的安全降级。调用预算模块测试覆盖失败计数和并发上限。当前配置每个 UTC 日最多 12 次模型调用，单次超时 60 秒。
