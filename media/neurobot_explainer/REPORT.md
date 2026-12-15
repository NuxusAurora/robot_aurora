# 《一句话，十个脚印》制作记录

这是 NeuroBot 的第一人称中文产品讲解。成片长 4 分 05.84 秒，共 9 章、6,146 帧，画幅 1920 × 1080，帧率 25 fps。MP4 提供无声画面，TXT 提供逐章口播正文与单列的画面提示，SRT 提供 54 条可在录音后调整的字幕。[分镜原文](story.json) · [字幕](NeuroBot-中文字幕.srt)

本页记录早期制作结果。公开仓库只提供分镜、字幕和制作代码。重做成片时需另备 NB-10 单步源视频，当前分镜的时长与下方历史成片不同。

## 取材和制作

| 内容 | 画面和数字依据 |
| --- | --- |
| G1 的身体和站立 | 片头、片尾及机身图取自项目随附的 G1 三维网格和站姿关键帧，摄影机围绕静止模型移动。受推恢复次数从 NB-03 的五组扰动试验汇总，神经修正 25/25，零修正对照 20/25。[G1 模型及许可证](../../assets/robots/unitree_g1/README.md) · [试验汇总](../../artifacts/reports/nb03/trials-20261204T153349Z-3cf8dd8d/summary.json) |
| 大脑、小脑、脊髓和守护器 | 目标保留原指令。迈步网络每 20 毫秒读反馈，独立守护器每 2 毫秒检查物理步。图中的回线表示身体反馈。[架构](../../docs/ARCHITECTURE.md) · [安全边界](../../docs/SAFETY_POLICY.md) |
| 一次落脚 | 15 秒双机位画面取自 NB-10 的原速仿真录像。录像每 20 个物理步取一帧，首帧对应第 20 步。右脚的接触状态随原记录中的离地和落地步号切换，录像结束后画面标明定格。[接触记录](../../artifacts/reports/nb10/demo-r4/run.json) |
| 按指令走十步 | NB-11 的真实自然语言任务从右脚起步。脚印出现的时刻取自通过验收的十次落脚。图中沿前进方向的位置由实测步幅累加，两脚之间的侧向间距为示意。全程骨盆前移 76.6 厘米，固定停止后双脚连续着地 2 秒。[任务证据包](../../artifacts/reports/nb11/mission-evidence.zip) · [任务汇总](../../artifacts/reports/nb11/summary.json) |
| 从八厘米修正到七厘米 | 这次对照使用结构化目标和本地课程规划器。首次三步为 8.07、7.99、8.01 厘米，候选通过 12/12 项独立验收，重跑原任务得到 7.08、6.99、7.05 厘米。图表直接读取两次尝试的测量值。[NB-11 报告](../../docs/NB11_REPORT.md) |
| 转身和验证范围 | 航向曲线由 NB-14 原任务的航向采样消除角度环绕后绘制，截到转身与迈步的交接点。左转 180.10° 后，右脚沿新朝向领先支撑脚 8.06 厘米。片尾交代标准平地、起伏地面试验与真机验证的进度。[转身记录](../../artifacts/reports/nb14/mission/attempt-2.json) · [同句任务复用](../../artifacts/reports/nb14/reuse/state.json) · [实施审计](../../docs/IMPLEMENTATION_AUDIT.md) |

## 复现

项目原有的 Python 3.11.16、MuJoCo 4.1.0 和 NumPy 2.4.6 用于 G1 离屏渲染。画面合成在独立的 Python 3.12.3 环境运行，仅需 Pillow 11.3.0。系统 FFmpeg 6.1.1 负责抽帧和 H.264 编码，FFprobe 读取媒体信息。中文字体使用 Noto CJK（系统包 `1:20230817+repack1-3`），拉丁字母与数字使用 DejaVu（`2.37-8`）。

在项目根目录运行以下命令。第一条在新的输出目录生成 MP4、TXT 和 SRT。第二条对本目录内的交付物和生成器进行独立测试。修改口播或节奏可编辑分镜原文和时间轴。[分镜原文](story.json) · [剪辑时间轴](edit.py) · [绘图代码](film.py) · [制作入口](build.py)

```bash
uv run --no-project --isolated --python /usr/bin/python3 --with 'Pillow==11.3.0' \
  python media/neurobot_explainer/build.py --output /tmp/neurobot-picture-edit
uv run --no-project --isolated --python /usr/bin/python3 --with 'Pillow==11.3.0' \
  python -m unittest discover -s media/neurobot_explainer -p 'test_film.py' -v
```

## 交付核验

2026-12-05 完成 9 项独立测试，全部通过。检查覆盖字幕逐字对应和时间连续性、脚印与验收记录一致、落点及转角数字、素材校验值、G1 透明视图的实际渲染、成片编码、章节起止和音轨数。另用 FFmpeg 完整解码 MP4 并开启遇错退出，返回码为 0。逐章抽取成片画面，核对了中文排版、图表和仿真回放。[独立测试](test_film.py)

| 文件 | SHA-256 |
| --- | --- |
| NeuroBot-无声画面.mp4 | `f49d0300c5f3c0d4bfc511c17d9ebe6c8b59a01ef37ce6ba8c5d213fe00e54b1` |
| NeuroBot-配音稿.txt | `ea5c52c5ec50f191e5c7f9141eb463d8da505a7ea19c8d0487b971736d243b10` |
| NeuroBot-中文字幕.srt | `163cb9884560ba584d8b755f7737c5343b77d899d9ffea90cb902f2c3b91ea2c` |
