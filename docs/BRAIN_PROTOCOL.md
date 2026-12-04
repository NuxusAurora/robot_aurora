# Brain 协议

Brain 是独立进程入口 `scripts/plan_task.py request.json`，输入为 `BrainRequest`：人类任务、统一 `RobotState` 和实验摘要。输出严格 `BrainReply`：目标、可选能力缺陷和解释。网络侧使用可配置的 HTTPS chat-completions JSON 接口，模型名、完整 endpoint 和密钥仅从环境变量读取；不假设 Astra 的服务地址或模型标识。

目标仅选择已验证的 stand、stop、emergency_stop，速度必须为零，最长 30 秒。Runtime 的 `command_for_goal` 再次校验并转成固定指令；Brain 无仿真对象、关节目标或权重写入接口。现有物理循环没有网络调用。未配置、超时、错误响应、非法技能均返回 stop。HTTP 超时是网络 I/O 超时；调用方应把 Brain 作为独立进程运行，不在实时循环等待它。

缺陷报告包含 target、problem、evidence、priority、expected_improvement 和 regression_requirements；现有站立、扰动、安全回归不可省略。实验摘要视作不可信数据。拒绝重定向和明文 HTTP，异常仅返回固定原因，避免远程正文或凭据进入日志。

`.env.example` 是配置示例，不自动加载。当前未发现已配置的 Brain 凭据，因此真实 Astra 的协议兼容性、模型可用性和语言理解尚未验收；本地 mock 测试不代表真实接入成功。

## Codex / Sol 实际接入（用户指定）

用户确认使用本机 Codex 的 Sol。`configs/brain.json` 显式配置 `gpt-6.2-sol` 和 T3 自带 Codex CLI 0.166.0 的绝对路径。`plan_task.py` 默认使用该配置；原 HTTP 适配器仍可选。已通过 ChatGPT 登录复用完成真实目标规划与缺陷报告，随后执行了一次两秒站立任务；证据见 `artifacts/reports/nb04/codex-sol-live.json`、`artifacts/reports/brain/`、`artifacts/reports/nb07/sol-task.log`。此前“真实 Astra 接入未验收”描述的是最初 HTTP 路径；当前接受的部署后端是 Sol，而不是把 Sol 标为 Astra。

调用在独立临时目录执行，使用只读沙箱，忽略用户配置，关闭 shell、插件、MCP 配置、浏览器、电脑控制、子代理和技能自动安装。只传入状态摘要与任务，输出须符合 JSON Schema 并再次经 Pydantic 校验。进程组有 60 秒硬超时。没有在物理循环中发出推理请求。

Brain 和 Evolver 共用 `data/memory/cognition.sqlite3` 的每日调用预算，UTC 日默认 12 次，所有尝试包括失败都计入上限；这不是账号剩余额度查询。单次传入业务 prompt 最多 32,000 字符，低推理强度，无应用层自动重试；禁用客户端无限连接重试。记录 CLI 提供的 input/output token 数，不将其冒充账单或额度百分比。预算不足时 Brain 返回 stop，Evolver 不启动训练。早期联调在计量模块加入前发生，历史总消耗不能由当前计数完整还原。

官方参考：[非交互结构化调用](https://learn.chatgpt.com/docs/non-interactive-mode)、[登录复用](https://learn.chatgpt.com/docs/auth)、[额度说明](https://learn.chatgpt.com/docs/pricing)。
