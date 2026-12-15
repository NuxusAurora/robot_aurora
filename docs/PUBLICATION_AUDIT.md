# NeuroBot 首次公开发布核验

2026-12-15，在本机从拟提交的 Git 文件清单导出独立副本，按锁定版本离线安装。发布分支为 `main`，沿用截至 `e3fce8c` 的 11 次项目提交。

## 发布范围

- 保留源码、配置、依赖锁、独立测试、仿真资产、阶段报告和复测所需的候选权重。首次在新机器运行时，按 [README](../README.md) 设置本机 Codex 路径，按需独立验收并登记模型。
- 不发布视频、运行数据库、实时模型注册表、虚拟环境或缓存。NB-08 连续实验仅保留报告所引用的第 14 轮及其父候选第 2 轮。长期训练的其余中间产物留在本机。
- 从 [NB-11 任务归档](../artifacts/reports/nb11/mission-evidence.zip) 提取七份只读 JSON，供阶段报告和工作台诊断直接引用。逐一核对与归档内容相同。历史日志中的绝对路径记录当时的运行环境。
- [G1 资产](../assets/robots/unitree_g1/SOURCE.json) 保留 [BSD-3-Clause 许可](../assets/robots/unitree_g1/LICENSE)。说明图片和变更记录取自同一上游修订，未随附的模型变体链接指向上游。动捕样本的署名及 CC BY 4.0 许可见[人体动作参考](../artifacts/reports/jump-human-reference-20261205/REPORT.md)。

## 无视频副本的复测

| 检查 | 结果 |
| --- | --- |
| Python 3.11.16 主测试目录，启用原生 Viewer | 285 项通过，无跳过 |
| Node.js 24.18.1 工作台全屏测试 | 4 项通过，无跳过 |
| Gitleaks 8.28.0 检查发布历史和导出文件 | 未发现匹配的密钥 |
| 检查视频扩展名、常见文件头和压缩归档 | 未发现视频 |

复测使用临时 Xvfb 21.1.12 和 Mesa 软件渲染，不增加项目运行时依赖。以下命令可在具备相同测试工具的 Linux 环境运行。

```bash
uv sync --frozen --no-build --python 3.11
LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NB01_TEST_VIEWER=1 \
  xvfb-run -a -s "-screen 0 1920x1080x24 +extension GLX" \
  .venv/bin/python -m unittest discover -s tests -v
node --test tests/workbench-fullscreen.test.mjs
```

以上结果覆盖项目主测试和工作台全屏测试。历史视频制作记录中的编码、逐帧和成片校验依赖原始媒体，本次未执行。各实验的验收结论与限制见[实施记录](IMPLEMENTATION_AUDIT.md)。
