# G1 向上起跳专项仿真

2026-12-05，在标准平地继续搜索髋、膝、踝的对称相位神经权重，训练仅按起跳表现选模。冻结的足底间隙候选在 8 个预留初态中全部确认向上起跳，足底峰值 8.96–9.13 毫米，较父模型平均增加 56.6%。25 厘米目标通过 0/8。各次初态只施加 ±0.001 rad 范围内的俯仰扰动。[逐例复验](holdout-height.json) · [同初态父模型](holdout-parent.json)

## 计分和复验

首轮搜索 1,080 个变体。训练中记录的最高足底间隙为 68.50 毫米，当时离地速度为 −1.159 m/s，腾空后的质心抬升为零，随后身体触地。旧规则把下降过程中的双脚腾空误计为跳高。复验规则要求首次合格腾空时没有非足部承重、双脚均连续至少 20 毫秒离地超过 1 毫米、全身质心离地时竖直速度为正且离地后至少上升 0.5 毫米。原始间隙另记供诊断。试验在首次合格腾空后的脚部触地、身体触地、Guardian 否决或窗口结束时停止记录，起跳评分不使用落地结果。[初轮最高间隙](first-search/generation-030.json) · [新判定](evaluate.py)

第二轮从父模型、上轮历史高点和首轮真实蹬地候选出发，按足底间隙、竖直离地速度、综合三种目标搜索 24 代，每代 36 个新变体。每个目标在一个训练初态和两个开发初态上按最差成绩选出冻结权重，然后在相同的八个预留初态复测。[选择记录与权重指纹](verified-search/training.json) · [逐代日志](verified-search.log)

| 权重 | 确认向上起跳 | 双脚最低足底峰值（mm） | 质心离地后抬升（mm） | 质心离地速度（m/s） | 腾空（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| [父模型](holdout-parent.json) | 8/8 | 5.78–5.81 | 1.52–1.53 | 0.183 | 70–72 |
| [足底间隙优先](holdout-height.json) | 8/8 | 8.96–9.13 | 1.43–1.67 | 0.177–0.190 | 72–74 |
| [蹬地优先](holdout-thrust.json) | 8/8 | 2.56–2.60 | 4.58–4.59 | 0.309–0.310 | 58–60 |
| [综合目标](holdout-coupled.json) | 8/8 | 3.96–4.01 | 4.36 | 0.302 | 66 |

“双脚最低足底峰值”取每帧最低碰撞足底点离地间隙在腾空期间的最大值。足底间隙优先候选的离地速度和质心抬升平均与父模型相近，最高点质心仍比仿真初始站姿低约 14 毫米。蹬地优先候选把质心向上离地速度从约 0.183 提高到 0.309 m/s，但足底间隙更小。两种改善尚未在同一候选上同时实现。

## 起跳与落地诊断

在代表性预留初态 4359，足底间隙优先候选离地前 120 毫秒内，左膝目标角变化率每一步都达到 1 rad/s，左髋俯仰和左踝俯仰分别有 88% 和 90% 的步数达到该变化率。左膝实测峰值 47.9 N·m（限值 139），左踝俯仰 13.8 N·m（限值 50）。这段数据表明关节目标的变化持续触及速率限制，实测力矩仍有明显余量。它只覆盖一个初态和一个时间窗口，无法单独推断更高跳跃的物理极限。[离地前遥测](push-off.json)

足底间隙优先候选的 8 次专项复验都正常推进到脚部触地。继续按现有完整仿真重放，8 次随后均出现非足部承重，并因腰俯仰请求力矩超限触发 Guardian。正式跳跃的普通验收规则据此为 0/8。候选留在实验目录，Guardian 保护、正式验收路径和正式权重沿用现有版本。[完整重放](post-landing-height.json) · [逐轴仿真限值](../../../assets/robots/unitree_g1/SIMULATION_LIMITS.json) · [正式验收](../../../core/evaluator/jump.py)

## 复测

使用现有 MuJoCo 4.1.0 和 NumPy 2.4.6。实验测试 5 项和跳跃、安全相关项目测试 41 项通过。测试包含冻结父模型、旧规则误判的真实权重复跑、首次非足部承重、落地结果不进入起跳评分和变异可复现性。[实验测试](verified-tests.log) · [项目测试](project-tests.log)

```bash
dir=artifacts/reports/jump-takeoff-only-20261205
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/test_takeoff.py" -v
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/search.py" "$dir/rerun" \
  --workers 8 --generations 24 --population 36 --initial "$dir/first-search/thrust.npy"
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/evaluate.py" "$dir/verified-search/height.npy" \
  827acc746c322a71eace523d55208b25ba24b6ecbdcba96d846774ec00a3b202 "$dir/holdout-height-rerun.json"
```
