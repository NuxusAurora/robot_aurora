# NeuroBot 10 秒动画样片制作记录

样片使用 Python 绘制机器人的侧视步态、左右脚落点和计数器。画面标记为“动作示意”。十次落点按左右脚交替生成，计数、落点和短提示音共用落地时刻，末尾两脚固定着地。口播截取用户的 01:55 录音中 8.31–12.86 秒，加入 0.23 秒片头留白，并做了音量整理与两条中文字幕。

成片为 1920×1080，30 帧每秒，共 300 帧。H.264 视频和 48 kHz AAC 音轨均为 10.00 秒。独立测试 4 项全部通过，覆盖交替落脚、计数、最终停稳、字幕边界、帧尺寸与提示音同步。用 FFmpeg 完整解码音画，复核四个时刻的最终画面，并对成片的原声片段做了本地回听转写。

制作依赖沿用现有讲解片的 Pillow 11.3.0，用于逐帧绘制，系统 FFmpeg 6.1.1 用于合成和验证。没有新增项目运行时依赖。

```bash
uv run --no-project --with 'Pillow==11.3.0' python \
  media/neurobot_animated/preview.py '/path/to/01-55.m4a' '/path/to/preview.mp4'
uv run --no-project --with 'Pillow==11.3.0' python \
  -m unittest discover -s media/neurobot_animated -p 'test_preview.py' -v
```

成片 SHA-256 为 `4cafe4c6011d7a731db52900668c62bd32561adbba40b08107815a714e5d784f`。
