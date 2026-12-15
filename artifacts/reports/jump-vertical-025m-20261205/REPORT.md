# G1 原地起跳 25 厘米复验

本轮在本机 MuJoCo 的标准平地搜索 **1,408 个候选评估条目**。冻结的最高候选在 8 个新初态中均完成双脚向上腾空，足底离地峰值为 **10.28–10.41 毫米**，每次腾空 76 毫秒。25 厘米通过 0/8，项目独立 Evaluator 完整验收通过 0/3。关机以达标为前提，本轮未触发。[冻结后独立复测](refinement-launch.json) · [完整资格决定](refinement/qualification-sole/decision.json)

## 实验与结果

- 第一轮评估 768 个条目。以上一版高度、蹬伸、下蹲和停稳权重为起点，并加入带预备加载的下蹲参考。按足底高度、离地时重心向上速度、承重时重心向上速度三种目标保留候选。[设置](experiment/settings.json) · [运行记录](search.log)
- 第二轮评估 640 个条目。用受保护回放中实际到达的关节目标重拟合参考，再微调蹬伸和收腿的相位与幅度。训练初态为 504241。冻结后分别在预留初态、新初态及项目资格初态验证。[设置](refinement/settings.json) · [运行记录](refinement.log) · [逐例运动数据](refinement-launch.json)

| 冻结候选 | 8 个新初态的双脚最低足底峰值 | 离地时重心向上速度 | 离地后重心上升 | 25 厘米完整验收 |
| --- | ---: | ---: | ---: | ---: |
| 足底高度优先 | 10.28–10.41 mm | 0.209–0.212 m/s | 2.03–2.10 mm | 0/3 |
| 离地速度优先 | 2.74–2.76 mm | 0.403 m/s | 7.87–7.89 mm | 0/3 |
| 承重上升速度优先 | 2.21–2.48 mm | 0.297–0.339 m/s | 4.21–5.51 mm | 0/3 |

足底高度使用双脚最低的足底碰撞球表面与地面的距离。最高候选的三次完整回放都在落地后于第 782 步触发左踝俯仰请求力矩保护。离地速度和承重速度优先的候选在完整回放中也触发保护，且均出现双脚以外的部位承重。[足底高度决定](refinement/qualification-sole/decision.json) · [离地速度决定](refinement/qualification-impulse/decision.json) · [承重速度决定](refinement/qualification-grounded/decision.json)

## 受限情况

独立复放种子 505103 时，在最高候选离地前 200 毫秒，双膝在全部 99 帧有效承重样本中都以 **1 rad/s** 的上限改变目标角。双髋 95/99 帧、双踝 76/99 帧达到同一上限。这六个轴的实测峰值力矩最高为对应上限的 33.8%。离地速度优先候选的双膝在 98/99 帧达到目标变化率上限，其六轴实测峰值力矩最高为对应上限的 44.2%。这些数据表明，两种动作的蹬伸阶段首先受到目标角变化率的约束。实测范围覆盖本轮动作和初态。[逐轴数据](refinement-launch.json) · [现有保护规则](../../../docs/SAFETY_POLICY.md)

## 复现

使用项目现有的 NumPy、MuJoCo 和 Python 环境。候选仅存在本报告目录。搜索和验证均经现有脊髓与 Guardian，独立 Evaluator 以 0.25 米为门槛。

3 项实验测试通过。全量回归运行 266 项，其中 263 项通过，1 项原生 Viewer 测试按默认设置跳过，2 项相机测试在默认 GLX 后端出现缺帧或初始化错误。用 `MUJOCO_GL=egl` 单独复跑这两项均通过。[实验测试](experiment-tests.log) · [全量回归](project-tests.log) · [相机复跑](camera-recheck.log)

```bash
dir=artifacts/reports/jump-vertical-025m-20261205
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python "$dir/test_launch.py" -v
.venv/bin/python "$dir/search.py" "$dir/experiment-rerun"
.venv/bin/python "$dir/search.py" "$dir/refinement-rerun" --refine-from "$dir/experiment-rerun" --generations 20 --population 32 --rng-seed 1842141
.venv/bin/python "$dir/measure_launch.py" "$dir/refinement-rerun" "$dir/refinement-launch-rerun.json" --fresh-holdout
```
