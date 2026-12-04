# NeuroBot v0.2 · Phase 0 环境审计

2026-12-04（UTC−07:00），在本机工作区 `/home/nuxusaurora/code/robot_aurora` 检查。内存与磁盘容量取自 06:11:55 的快照。

**结论**　这台 ThinkBook 具备试运行单个 Unitree G1 的条件。项目要求的 Python 3.11 已就绪，NVIDIA 驱动可以枚举 GPU，当前桌面可以建立硬件 OpenGL 上下文。主要限制是工程所在分区仅余 **16.83 GiB**。建议确认后在现有分区做一次短时 NB-01，长期训练数据另行规划。G1 的实际加载、显示和步进仍待验收。

## 本机实测

| 检查项 | 检测结果 | 复核命令 |
| --- | --- | --- |
| 系统与 CPU | Ubuntu 24.04.5 LTS，内核 `6.14.0-27-generic`，x86_64，glibc 2.39。DMI 为 Lenovo ThinkBook 16 G7+ IAH。Core Ultra 9 285H，16 个逻辑 CPU 在线。虚拟化检测返回 `none`。 | `cat /etc/os-release`、`uname -srmo`、`getconf GNU_LIBC_VERSION`、`lscpu`、`systemd-detect-virt` |
| 内存 | 系统可见 30.78 GiB，当时可用 23.04 GiB。交换空间 2.00 GiB，当时占用为 0。 | `free -h`、`cat /proc/meminfo` |
| 工程磁盘 | 工作区、用户主目录和 `/tmp` 共用 `/dev/nvme0n1p7` 的 ext4 根文件系统，总量 95.06 GiB，可用 16.83 GiB（18.08 GB），已用率 82%。其余大容量 NTFS 分区均未挂载。 | `findmnt -T .`、`df -B1 --output=target,size,used,avail,pcent .`、`lsblk -o NAME,TYPE,SIZE,FSTYPE,FSAVAIL,MOUNTPOINTS -e 7` |
| 显卡与驱动 | NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB 显存，计算能力 12.0，驱动 580.178.04。PCI 还列出 Intel 核显。 | `lspci -nnk`、`nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv` |
| CUDA | `nvidia-smi` 报告驱动支持 CUDA 13.0。`libcuda.so.1` 初始化成功，Driver API 返回 13000，枚举到 1 个设备。PATH 中没有 `nvcc`，系统动态库索引未发现 `libcudart`，常规路径和 dpkg 中也未检出系统 CUDA Toolkit。 | `nvidia-smi`、`command -v nvcc`、`ldconfig -p`、下方驱动探测 |
| 桌面渲染 | X11 会话，`DISPLAY=:1`。GLX 1.4，直接渲染开启。1×1 离屏缓冲区成功绑定至 NVIDIA OpenGL 4.6.0 上下文，渲染器为 RTX 5060 Laptop。 | `xdpyinfo`、`nvidia-settings --glxinfo` |
| Python 与 Git | 默认 `/usr/bin/python3` 为 3.12.3。uv 0.12.5 管理的 `~/.local/bin/python3.11` 为 **3.11.16**，具有 `venv`、`ensurepip` 和 pip 26.2.1。Git 2.43.0 可用。工作区尚未初始化 Git，`git status` 返回 128。 | `python3 --version`、`python3.11 --version`、`python3.11 -m pip --version`、`uv --version`、`git --version`、`git status --short --branch` |

### 既有 MuJoCo、PyTorch 和 ROS 环境

检查了系统 Python 3.12.3、uv 的 Python 3.11.16 和 3.14.0，以及发现的两个 uv 工具虚拟环境。通过模块查找及发行包元数据，均未检出 MuJoCo（含 `mujoco-core` 和旧版 `mujoco-py`）、PyTorch、`rclpy` 或 `rospy`。当前会话没有激活 venv 或 Conda 环境。PyTorch 的 GPU 张量运算留待训练阶段实测。

在用户主目录的开发路径、`/opt`、`/usr/local` 查找了虚拟环境、Conda 和目标包标记，并核对系统已安装包。未发现 ROS 发行版、`/opt/ros`、`ros2` 或 `roscore` 命令。`ROS_DISTRO` 未设置。此结论覆盖上述本机路径和解释器。

以下两段可在本机复核驱动和 Python 模块。第一段直接调用 CUDA Driver API。第二段逐个检查发现的解释器。

```bash
python3 -B - <<'PY'
from ctypes import CDLL, byref, c_int

cuda = CDLL("libcuda.so.1")
version, count = c_int(), c_int()
for name, arg in (("cuDriverGetVersion", byref(version)), ("cuInit", 0),
                  ("cuDeviceGetCount", byref(count))):
    status = getattr(cuda, name)(arg)
    print(name, status)
    if status:
        raise SystemExit(status)
print("Driver API", version.value, "devices", count.value)
PY
```

```bash
for python_bin in /usr/bin/python3 "$HOME/.local/bin/python3.11" \
    "$HOME"/.local/share/uv/python/cpython-3.14.0-*/bin/python3.14 \
    "$HOME"/.local/share/uv/tools/*/bin/python; do
    test -x "$python_bin" || continue
    "$python_bin" -B - <<'PY'
import sys
from importlib.util import find_spec

print(sys.executable, {m: bool(find_spec(m)) for m in
                       ("mujoco", "mujoco_py", "torch", "rclpy", "rospy")})
PY
done
```

## G1 模型与安装方案

建议固定 Menagerie 提交 `98a70c569c4c1b6da467a20012f766ee1f8dc521`。标准入口 `unitree_g1/scene.xml` 包含地面和 `g1.xml`。按该提交的 XML 与 GitHub 文件清单比对，35 个引用的 STL 全部在 `assets/` 中，合计 19,666,440 字节（18.76 MiB）。模型许可为 BSD-3-Clause，取用时应一并保留目录中的 `LICENSE`。[场景入口](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1/scene.xml) · [资源清单](https://api.github.com/repos/google-deepmind/mujoco_menagerie/contents/unitree_g1/assets?ref=98a70c569c4c1b6da467a20012f766ee1f8dc521) · [模型许可](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1/LICENSE)

模型 README 标注 MuJoCo 2.3.4 起。这一提交的 XML 使用了 3.1.3 引入的 `inheritrange` 属性。建议以固定版本的实际加载作为兼容性验收。XML 声明了 29 个受驱关节，躯干和骨盆各有陀螺仪和加速度计。双脚各有 4 个足底碰撞几何体。NB-01 可按左右脚几何体与地面的有效接触生成足底状态，并用接触和离地样本验证。[G1 模型说明](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1/README.md) · [G1 模型定义](https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1/g1.xml) · [MuJoCo 3.1.3 发行说明](https://mujoco.readthedocs.io/en/3.1.3/changelog.html)

建议在 NB-01 用现有 Python 3.11.16 创建项目专用虚拟环境，在 CPU 上运行物理步进，用 X11 打开 Viewer。官方 `mujoco-core[rendering]` 提供引擎与经典 `mujoco.viewer`。此配置可沿用现有显示驱动，依赖清单不需要 CUDA Toolkit、PyTorch 或 ROS。[MuJoCo 4.1.0 安装与 Viewer 说明](https://mujoco.readthedocs.io/en/4.1.0/python.html#installation)

| 候选依赖 | 用途 | 已核对的发布信息 |
| --- | --- | --- |
| `mujoco-core[rendering]==4.1.0` | MuJoCo 引擎、Python 绑定和 Viewer | 要求 Python ≥3.11，提供匹配本机的 CPython 3.11、manylinux x86-64 wheel。[PyPI](https://pypi.org/project/mujoco-core/4.1.0/) |
| `numpy==2.4.6` | 状态和传感器数组 | 有 CPython 3.11、manylinux x86-64 wheel。[PyPI](https://pypi.org/project/numpy/2.4.6/) |
| `glfw==2.11.0` | Viewer 窗口与 OpenGL 上下文 | 有 manylinux 2.28 x86-64 wheel。[PyPI](https://pypi.org/project/glfw/2.11.0/) |
| `PyOpenGL==3.1.10` | Python OpenGL 绑定 | 有 Python 3 通用 wheel。[PyPI](https://pypi.org/project/PyOpenGL/3.1.10/) |

已将 PyPI 文件的 Python 版本约束和平台标签与本机 Python 3.11 的支持标签逐项比对。四个匹配的 wheel 下载量合计 **28.61 MiB**。安装后还要计入解压、缓存、模型检出和日志。当前余量适合最小场景和短日志。整个根文件系统总量低于操作册给出的约 200 GB 长期规划，训练前需要确定可用的数据目录。

## 阶段交付与待验收项

- **已完成与文件变更**　在原为空的工作区保存了[操作册正文](../CODEX_MANUAL.md)、写入了[项目的 15 条规则](../AGENTS.md)，并生成本审计报告。初始工作区没有 README、架构、安全策略或实施审计文档。本次以操作册为依据，仅新增上述三份文档。
- **待用户确认**　建议沿用当前分区执行最小 NB-01。长期数据可在确定存储位置后单独安排。
- **确认后的操作**　为 Python 3.11.16 创建项目虚拟环境，锁定并安装表中的版本，记录依赖清单。按上述提交取用 G1 子目录并保留许可。在本地桌面加载标准场景，核对 Viewer、物理时间推进、关节、基座姿态和双脚接触，保存短程日志与实际测试结果至 NB-01 阶段报告。
- **当前验收状态**　环境检查完成。G1 运行验收和训练均未执行。本阶段未安装软件、修改驱动或系统 CUDA，也未操作分区或删除开发环境。
