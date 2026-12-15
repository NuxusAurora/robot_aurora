# 本地 G1 仿真采用同型号公开模型的最大限值

2026-12-05，本地 MuJoCo 按用户指令切换到同型号官方模型中逐轴可核验的最大速度和力矩限值。六轴从 30 rad/s、35 N·m 提至 37 rad/s、50 N·m，其余二十三轴原值已达到查到的同型号最大值。本次按 G1 `g1_29dof_rev_1_0`、`mode_machine=5` 核对。宇树 RL Gym 的同名 URDF 给出完整匹配的一套数据，执行层在标准仿真入口读取它，Guardian 与 MuJoCo 采用同一组有效力矩限值。[当前限值快照](../../../assets/robots/unitree_g1/SIMULATION_LIMITS.json) · [逐轴比对](limits-comparison.json) · [宇树同型号 URDF](https://github.com/unitreerobotics/unitree_rl_gym/blob/bd00c6a2a175613eb0599ac796c4240e4ffc527d/resources/robots/g1_description/g1_29dof_rev_1_0.urdf)

| 关节组 | 轴数 | 实测速度上限 | 力矩上限 |
| --- | ---: | ---: | ---: |
| 髋俯仰、髋偏航、腰偏航 | 5 | 32 rad/s | 88 N·m |
| 髋侧倾、膝 | 4 | 20 rad/s | 139 N·m |
| 踝俯仰、踝侧倾、腰俯仰、腰侧倾 | 6 | 37 rad/s | 50 N·m |
| 肩、肘、腕滚转 | 10 | 37 rad/s | 25 N·m |
| 腕俯仰、腕偏航 | 4 | 22 rad/s | 5 N·m |

核对范围包括宇树 ROS URDF、同版本 ROS MJCF、官方 MuJoCo XML、RL Gym URDF、RL Lab 普通训练和动作模仿两种配置，附录数据包含来源提交与文件摘要。官方型号表给出晚期 G1+ 的踝部 61.5 N·m、腰部 90 N·m，对应不同执行器配置和平台。关节角度继续受本地 MJCF 机械范围约束，目标角变化率采用项目现有的 1 rad/s。发布文件的 `velocity` 字段是关节速度，查到的同型号资料没有对应的目标角变化率字段。[官方型号区分](https://github.com/unitreerobotics/unitree_ros/blob/38a9b00ecbff0b70e85a7627eb9c65db9a2341f7/robots/g1_description/README.md#L17-L43) · [仿真安全边界](../../../docs/SAFETY_POLICY.md)

## 复测结果

| 同权重、同初态 | 35 N·m 配置 | 50 N·m 配置 |
| --- | --- | --- |
| 上轮搜索中有效脚底间隙最高的候选 | 7.797 mm，第 778 步后踝俯仰请求力矩停机 | 7.980 mm，第 1191 步身体接地，第 1197 步后腰俯仰请求力矩停机 |
| 上轮最稳的冻结候选 | 5.792 mm，站稳 2 秒 | 5.799 mm，站稳 2 秒 |
| 按视频时序拟合的双平台候选 | 完成 1158 步，腰俯仰请求力矩停机，未离地 | 完成 1159 步，腰俯仰请求力矩停机，未离地 |

25 厘米目标的三个预留初态实测足底间隙为 5.790–5.811 mm，均站稳 2 秒，保护停机 0 次，高度验收 0/3。安全专项 31 项通过，包含踝部 40 N·m 请求能够积分，以及超出新上限的请求被否决。正常仿真启动日志确认了新限值快照及来源。EGL 全量回归 265 项通过，1 项可选原生 Viewer 测试跳过。[成对跳跃回放](verification/replays.json) · [25 厘米独立验收](verification/qualification-025m/decision.json) · [安全专项测试](safety-tests.log) · [项目回归](regression.log)

用下列命令将物理复测写入一个新的目录。

```bash
dir=artifacts/reports/g1-official-max-limits-20261205
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/replay.py" /tmp/neurobot-g1-official-max-replay
```
