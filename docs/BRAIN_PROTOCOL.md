# Brain 协议

Brain 是独立进程入口 `scripts/plan_task.py request.json`，输入为 `BrainRequest`：人类任务、统一 `RobotState` 和实验摘要。输出严格 `BrainReply`：目标、可选能力缺陷和解释。网络侧使用可配置的 HTTPS chat-completions JSON 接口，模型名、完整 endpoint 和密钥仅从环境变量读取；不假设 Astra 的服务地址或模型标识。

目标可以选择 stand、stop、emergency_stop。主机从注册表只读查询已激活的运动版本后，还可以向 Brain 开放 step_in_place。两种认知后端都会检查返回的技能。各技能目标速度为零，时长上限为 30 秒。Runtime 的 `command_for_goal` 再次校验目标，踏步任务只从已接受的配套快照加载模型。现有物理循环没有网络调用。未配置、超时、错误响应、非法技能均返回 stop。HTTP 超时是网络 I/O 超时；调用方应把 Brain 作为独立进程运行，不在实时循环等待它。

缺陷报告包含 target、problem、evidence、priority、expected_improvement 和 regression_requirements；现有站立、扰动、安全回归不可省略。实验摘要视作不可信数据。拒绝重定向和明文 HTTP，异常仅返回固定原因，避免远程正文或凭据进入日志。

`.env.example` 是配置示例，不自动加载。当前未发现已配置的 Brain 凭据，因此真实 Astra 的协议兼容性、模型可用性和语言理解尚未验收；本地 mock 测试不代表真实接入成功。

## Codex / Sol 实际接入（用户指定）

用户确认使用本机 Codex 的 Sol。`configs/brain.json` 显式配置 `gpt-6.2-sol` 和 T3 自带 Codex CLI 0.166.0 的绝对路径。`plan_task.py` 默认使用该配置；原 HTTP 适配器仍可选。已通过 ChatGPT 登录复用完成真实目标规划与缺陷报告，随后执行了一次两秒站立任务；证据见 `artifacts/reports/nb04/codex-sol-live.json`、`artifacts/reports/brain/`、`artifacts/reports/nb07/sol-task.log`。此前“真实 Astra 接入未验收”描述的是最初 HTTP 路径；当前接受的部署后端是 Sol，而不是把 Sol 标为 Astra。

调用在独立临时目录执行，使用只读沙箱，忽略用户配置，关闭 shell、插件、MCP 配置、浏览器、电脑控制、子代理和技能自动安装。只传入状态摘要与任务，输出须符合 JSON Schema 并再次经 Pydantic 校验。进程组有 60 秒硬超时。没有在物理循环中发出推理请求。

Brain 和 Evolver 共用 `data/memory/cognition.sqlite3` 记录 Sol 用量。项目默认每日不限次数，`configs/brain.json` 中的 `daily_call_limit` 为 `null`，省略该字段也表示不限次。自计量模块启用起，成功和失败的尝试都按 UTC 日计数，并汇总 CLI 返回的输入与输出 token。单次业务 prompt 最多 32,000 字符，应用层只请求一次，CLI 使用低推理强度并关闭无限连接重试。

官方参考：[非交互结构化调用](https://learn.chatgpt.com/docs/non-interactive-mode)、[登录复用](https://learn.chatgpt.com/docs/auth)、[额度说明](https://learn.chatgpt.com/docs/pricing)。

对于 `step_in_place`，`max_duration` 表示踏步阶段的时长上限。运行时向下对齐到 2 ms 物理步，最晚在第 14,999 步发起普通停步，以便在第 15,000 步的硬截止前交接。制动、固定站姿和停止后的保持由本地运行时调度。摩擦系数由本机入口选择。回滚到无运动版本时，Brain 的可选技能自动恢复为站立、停止和急停。[正式入口说明](NB09_REPORT.md)

## NB-11 任务解释入口

`run_robot.py` 使用 `interpret(BrainRequest)` 获取保留指令原文的 `Objective`。例如“向前走十步”对应 `kind=walk, steps=10`，未指定的起步侧、步幅与时长留空。能力可用性由执行时的注册表确定。遇到无法表示的约束，协议允许 `unmodeled` 和具体的 `unmet`。自然语言解释失败会保存原文、实施安全停止并返回未完成状态。显式任务 JSON 可通过 `--objective` 送入相同的任务监督流程。原有 `plan_task.py` 与 `run_task.py` 保留单项固定目标接口。[Objective 与解释校验](../core/interfaces/mission.py) · [正常运行入口](../scripts/run_robot.py)

`turn_then_walk` 表示原地转身后沿新朝向行走。`turn_degrees` 以度为单位，左转为正，右转为负。`steps` 只计转完之后的前进落脚。旧任务可以省略转角。入口对明确的左右方向、半圈或度数、前进步数及先后顺序进行复核。[任务校验](../core/interfaces/mission.py)
