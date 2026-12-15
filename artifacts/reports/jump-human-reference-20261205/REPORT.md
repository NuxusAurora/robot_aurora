# G1 人体垂直跳动捕转写

2026-12-05，在 MuJoCo 标准平地直接转写人体反向下蹲跳时，8 个预留初态都未形成有效起跳。重新对齐髋、膝、踝发力时序，与既有小跳权重结合并微调蹬伸到收腿的交接后，8 个新初态均确认向上起跳，足底间隙峰值为 10.22–10.38 毫米。配对旧模型均值 9.39 毫米，新候选均值 10.28 毫米，提高约 9.5%。25 厘米目标通过 0/8。[续跑复验](release-search/holdout-height.json) · [配对基线](release-search/holdout-parent.json)

## 人体动作参考

[JUMP_01.zip](JUMP_01.zip) 原样取自 Mateo Rico-Garcia、Juan Sebastian Botero-Valencia 和 Ruber Hernández-García 于 2022 年发布的 [Vertical Jump Data From Inertial and Optical Motion Tracking System](https://doi.org/10.5281/zenodo.6600752)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可使用。本实验从光学标记中提取的关节角和 G1 动作轨迹为后续处理结果。

使用 Rico-Garcia 等发布的 100 Hz 光学动捕 `JUMP_01`。按左右腿的髋、膝、踝和足端标记点，估算矢状面关节角，将双侧平均后作为 G1 三轴参考。个别缺失点做线性插值。以两侧前足标记点同时高于起始高度来近似离地时刻，所得数据为下蹲最低帧 4.07 秒、离地约 4.38 秒、离地后骨盆标记点最高上升约 22.1 厘米。这个人与 G1 使用了不同高度指标。人体值来自单次骨盆标记点测量，G1 报告的是全身质心和双脚最低足底间隙。这里只转写腿部动作。[公开动捕](https://zenodo.org/records/6600752) · [采集方法](https://www.mdpi.com/2306-5729/7/8/116) · [提取结果](refinement/capture.json)

将原节奏、缩幅、延长蹬伸作为对照。初轮搜索 800 个变体，第二轮从初轮第 14 代的检查点继续搜索 384 个变体，在四个分支分别对人体参考的髋膝踝幅度、下蹲和蹬伸时长、逐轴时序、踝部蹬伸与父模型混合比例进行选择。用一个训练初态及两个开发初态选取候选后，冻结权重再运行八个未参与选择的平地俯仰初态。复验确认至少 20 毫秒的双脚离地、离地时质心向上、离地后存在可测的质心抬升。落地表现不参与评分。[首轮训练](search/training.json) · [续训冻结权重](refinement/training.json) · [首轮复验](holdout-initial/hybrid_thrust.json)

| 配对模型 | 向上起跳 | 足底峰值（mm） | 质心离地速度（m/s，均值） | 质心离地后上升（mm，均值） |
| --- | ---: | ---: | ---: | ---: |
| [上一轮最高权重](holdout/parent.json) | 8/8 | 9.30–9.39 | 0.183 | 1.53 |
| [人体原节奏转写](holdout/native.json) | 0/8 | — | — | — |
| [人体轨迹独立调参](holdout/human_height.json) | 0/8 | — | — | — |
| [结合既有策略，足底间隙优先](holdout/hybrid_height.json) | 8/8 | 8.83–9.42 | 0.228 | 2.44 |
| [结合既有策略，蹬地速度优先](holdout/hybrid_thrust.json) | 8/8 | 6.73–7.19 | 0.251 | 2.98 |

## 蹬伸到收腿的微调

从上表的两份组合权重出发，在离地附近细调髋、膝、踝的蹬伸及收腿相位，共搜索 18 代 648 个变体。冻结权重在另一组 8 个预留初态上与上一轮最高权重配对。高度候选在每个初态都提高了足底峰值和质心抬升，腾空均为 76 毫秒。该候选的平均质心离地速度从 0.181 升至 0.215 m/s，离地后平均质心抬升从 1.50 升至 2.14 毫米。另一候选有单次质心上升 4.23 毫米，八次平均为 2.58 毫米，足底峰值仍低于本轮最高候选。[微调权重与开发结果](release-search/training.json) · [逐代日志](release-search.log) · [蹬伸候选复验](release-search/holdout-push_off.json)

## 跳不高的实测原因

人体样本的下蹲最低点到估计离地只有约 0.31 秒。蹬伸期间估算膝角峰值变化约 11.4 rad/s，踝角约 18.0 rad/s。把这些角度作为 G1 位置伺服的参考时，既有目标角变化率为 1 rad/s。它约束的是伺服目标，相对于关节实测速度是独立的量。原节奏转写的代表性回放中，在计划蹬伸窗口内，单侧膝目标与实际施加目标的差最多约 0.64 rad，踝约 0.87 rad。该回放在双脚未形成有效向上起跳时以身体触地结束。现有跳跃接口只对髋、膝、踝输出神经修正，摆臂驱动缺席。两者都限制了人体动作直接迁移的程度。[逐步目标与质心遥测](trace.json) · [仿真保护边界](../../../docs/SAFETY_POLICY.md) · [运动输出协议](../../../core/locomotion/protocol.py)

本轮保留 Guardian，研究候选均留在隔离目录。8 次有效起跳记录截至首次脚部触地。回放左右画面分别在身体触地和合格腾空后的首次足部触地前最后采样帧定格，时间按半速播放。实验未评定落地稳定性。

## 复测

6 项实验测试与 41 项跳跃、安全回归通过。参考数据原始压缩包来自 Zenodo，已校验该记录提供的 MD5，SHA-256 为 `ba0da001d37834aec9c85f4795c63048c392b73752ab91398b0ca97847609982`。[实验测试](continuation-tests.log) · [项目回归](project-tests.log)

```bash
dir=artifacts/reports/jump-human-reference-20261205
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/test_human_jump.py" -v
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/human_jump.py" search "$dir/initial-rerun"
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/human_jump.py" search "$dir/refinement-rerun" \
  --checkpoint "$dir/initial-rerun/generation-014.json" --generations 12 --population 32 --workers 5
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/human_jump.py" verify "$dir/refinement" "$dir/holdout-rerun"
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/human_jump.py" trace "$dir/refinement" "$dir/trace-rerun.json"
OPENBLAS_NUM_THREADS=1 .venv/bin/python "$dir/release_search.py" "$dir/refinement" "$dir/release-rerun"
```
