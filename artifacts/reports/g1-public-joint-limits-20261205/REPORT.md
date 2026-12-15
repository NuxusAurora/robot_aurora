# G1 官方关节限值与跳跃保护对照

## 本地仿真已采用官方模型限值

按用户指令，本地 MuJoCo 的 Guardian 以官方 URDF 的逐轴 `velocity` 字段作为实测速度上限。角度和力矩均取 URDF 与现有 MJCF 边界的交集，MuJoCo 的执行器力矩钳制与 Guardian 使用同一力矩范围。档案覆盖全部 29 轴，快照 SHA-256 为 `ae9c270cf9560cb1bdd08da7e1c78c9cfed543265aa766759be9842f95b24753`。目标角变化率沿用 1 rad/s，因为官方模型没有相应字段。走步和踏步停稳仍各自按已经发布的验收判据测量。[运行时限值数据](../../../assets/robots/unitree_g1/URDF_LIMITS.json) · [仿真安全边界](../../../docs/SAFETY_POLICY.md)

同一视频节奏候选上次在完成 501 个物理步后被左踝速度保护否决。切换后完成 1158 步，接着因腰俯仰请求力矩超过 35 N·m 在积分前被否决，完整离地次数仍为零。小幅搜索候选及原地小跳基线仍只落回起跳台。既有 25 厘米候选在三个预留初态的足底峰值间隙仍为 5.734–5.761 mm，全部站稳 2 秒，高度验收为 0/3。[切换后平台回放](runtime-replays.json) · [25 厘米独立复测](runtime-height-025m/decision.json)

项目回归收录 261 项，默认图形后端通过 258 项，两个相机用例因 GLX 无法创建渲染上下文而失败，切换 EGL 单独复跑后均通过。一个需显式开启的原生窗口用例跳过。Guardian 与站立小脑专项复跑 24 项通过，限值审计专项 2 项通过。[项目回归输出](runtime-regression.log) · [EGL 相机复测](runtime-camera-tests.log) · [Guardian 专项测试](runtime-guardian-tests.log) · [审计专项测试](runtime-audit-tests.log)

## 切换前的实测对照

2026-12-05，在现有双平台 MuJoCo 场景重放了四个跳跃候选。用宇树公开的 `g1_29dof_rev_1_0.urdf` 逐关节检查位置、速度和测得的执行器力矩。按视频拟合的候选在第 502 个物理步因左踝俯仰达到 **2.630 rad/s** 被项目 Guardian 否决。所选 URDF 中该关节的 `velocity` 为 **30 rad/s**。两者的差异在实际失败轨迹里重现。审核只读取现有受保护仿真的状态。[逐轴数据](measurements.json) · [原跳跃实验](../jump-video-reproduction-20261205/REPORT.md)

## 采用的公开数值

本地 MuJoCo Menagerie 模型由同名 G1 URDF/MJCF 模型系列派生。本次对照取宇树 ROS 仓库提交 `7c40519e02d7dd16c06b25fe3fa3b67fdeb7cd74` 中的 29 自由度 URDF，按 29 个执行器的关节名匹配。公开模型速度和力矩字段用于独立复核现有仿真输出。[官方 URDF](https://github.com/unitreerobotics/unitree_ros/blob/7c40519e02d7dd16c06b25fe3fa3b67fdeb7cd74/robots/g1_description/g1_29dof_rev_1_0.urdf) · [本地模型来源](../../../assets/robots/unitree_g1/SOURCE.json)

| 关节组 | 官方 URDF `velocity` | 官方 URDF `effort` | 本地 MJCF 力矩上限 |
| --- | ---: | ---: | ---: |
| 髋俯仰、髋偏航、腰偏航 | 32 rad/s | 88 N·m | 88 N·m |
| 髋侧倾、膝 | 20 rad/s | 139 N·m | 139 N·m |
| 踝俯仰、踝侧倾、腰俯仰、腰侧倾 | 30 rad/s | 35 N·m | 50 N·m |
| 肩、肘、腕滚转 | 37 rad/s | 25 N·m | 25 N·m |
| 腕俯仰、腕偏航 | 22 rad/s | 5 N·m | 5 N·m |

宇树同型号的 Isaac Lab 基础配置对踝及腰俯仰、侧倾使用 37 rad/s、25 N·m，模仿训练配置使用 37 rad/s、50 N·m。宇树还公开了按电机型号的扭矩–速度曲线，区分满扭矩速度、空载速度和驱动/制动方向。产品页的膝关节最大扭矩按 G1 和 G1 EDU 分别列 90、120 N·m。公开值分别服务于模型、训练和型号规格。所查资料没有提供原厂跳远动作逐轴保护阈值或位置指令变化率。[宇树基础和模仿训练配置](https://github.com/unitreerobotics/unitree_rl_lab/blob/4e08d9650515e08d4189d160dd669266792db3fe/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py#L397-L645) · [电机曲线](https://github.com/unitreerobotics/unitree_rl_lab/blob/4e08d9650515e08d4189d160dd669266792db3fe/source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree_actuators.py#L10-L34) · [官方产品规格](https://www.unitree.com/g1/)

## 用在跳跃复核中的结果

四次回放共复核 6,101 帧 Guardian 已验证状态，包括每次的初始帧。测得的位置、速度及执行器力矩均在该 URDF 标量范围内。另单独读取了两次保护停机前已积分但遭否决的状态，分别出现 2.630 rad/s 的左踝俯仰和 3.318 rad/s 的腰俯仰峰值。两次的超速关节仍低于对应 URDF 速度字段。被否决的状态没有作为有效控制轨迹或者验收通过处理。[逐帧计数与否决状态](measurements.json)

切换前的 Guardian 使用统一的 2 rad/s 实测速度硬边界和 1 rad/s 目标角变化率。URDF 的速度字段与前者可作数值对照，后者在 URDF 里没有对应字段。[项目规则](../../../AGENTS.md) · [运行时检查](../../../core/guardian/safety.py)

## 复查

审计代码使用项目已有的 MuJoCo、NumPy 和 Python XML 解析库。两项专项测试通过，覆盖来源摘要和逐轴边界判断。以下命令使用当前本地仿真边界生成一份新的离线复核结果。

```bash
dir=artifacts/reports/g1-public-joint-limits-20261205
curl -fL https://raw.githubusercontent.com/unitreerobotics/unitree_ros/7c40519e02d7dd16c06b25fe3fa3b67fdeb7cd74/robots/g1_description/g1_29dof_rev_1_0.urdf \
  -o /tmp/neurobot-g1-7c40519.urdf
.venv/bin/python "$dir/audit.py" /tmp/neurobot-g1-7c40519.urdf /tmp/neurobot-g1-audit.json
```

[审计源码](audit.py) · [专项测试输出](tests.log)
