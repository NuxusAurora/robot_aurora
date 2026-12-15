# 跳跃力矩限位处理与复测

2026-12-05，在本地 MuJoCo 的既有跳跃入口加入目标角限位处理。执行层根据已校验的关节位置和速度，将小脑给出的目标放入位置、目标角变化率与允许请求力矩的交集，并预留按当前关节速度预计的 8 毫秒行程。交集为空时仍由 Guardian 独立裁决。既有官方 29 轴限值与正常停止、急停行为继续适用。[跳跃目标生成](../../../core/locomotion/spinal.py) · [受保护物理执行](../../../simulation/motion_env.py)

## 停机诊断与成对比较

上次按视频时序拟合的权重，在第 1158 步完成后，腰俯仰实测力矩已是 35 N·m，下一步原目标隐含 42.769 N·m 的请求力矩。在该状态下，不超力矩的目标上端是 −0.01554 rad，既有目标角变化率允许的下端是 −0.002 rad，两者没有交集。新限位处理在接近边界时可提前调整目标，这个已明显跌倒的候选在原保护点仍被否决。[停机帧实测](waist-stop.json)

24 个相同权重、相同初态的成对复跑中，两种执行方式各有 7 次 Guardian 停机。新处理有两次避开了较早的左踝请求力矩超限，分别从第 777 步推进到第 1424 步、从第 669 步推进到第 1313 步，随后各在腰或肩触发保护，两例仍未站稳。可在限值内修正的腰部请求通过专项仿真测试，超过目标变化率所能纠正的请求仍在控制写入前被否决。[成对回放](paired-replays.json) · [目标限位专项测试](target-shaping-tests.log)

## 识别跌倒后足底抬高的误计分

第一轮搜索记录一份 225.793 mm 的足底峰值。检查刚体接触发现，候选早在第 1055 步就有非足部承重，达到该峰值时身体仍有地面支撑。重放同一权重，排除首次非足部承重之后的足底抬高，有效腾空峰值为 3.987 mm，且落地未站稳。当前独立评估在发现非足部承重时拒绝该次试验，正在续训的旧检查点会重算缺少此观测的候选数据。[误计分原值与复跑](paired-replays.json) · [运行时接触测量](../../../simulation/jump.py) · [接触验收](../../../core/evaluator/jump.py) · [旧检查点复测](checkpoint-test.log)

修正计分后从第一轮选出的稳定小跳权重开始，再搜索 288 个新候选。最高有效足底间隙 7.797 mm 的候选后来触发左踝请求力矩保护。按三个开发初态选择后，仍使用第一轮留下的稳定候选。独立的三个预留初态测得足底峰值为 5.783–5.804 mm，全部落地并站稳 2 秒，无身体着地或保护停机。相同初态下上一版权重为 5.725–5.751 mm。普通小跳验收 3/3，25 厘米验收 0/3。[第一轮搜索](height-search/training.json) · [修正后的搜索](verified-search/training.json) · [普通跳跃验收](qualification-small/decision.json) · [同初态基线](baseline-small/decision.json) · [25 厘米验收](qualification-025m/decision.json)

## 复查

使用项目既有 MuJoCo 和 NumPy。EGL 环境中的全量回归 265 项通过，1 项需显式启用的独立原生 Viewer 测试跳过。专项覆盖可达的力矩修正、提前调整、不可达目标的独立否决、身体接触计分、旧检查点复读和跳跃相机。成对复跑只切换跳跃目标限位处理，两组都经相同 Guardian。

```bash
dir=artifacts/reports/jump-torque-recovery-20261205
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/compare.py" /tmp/neurobot-jump-paired-replay.json
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
```

[跳跃专项测试](jump-tests.log) · [项目回归](final-regression.log)
