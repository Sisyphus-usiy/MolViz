# MolViz · 分子视界

在同一套工具里打开分子结构、调整构型、提交计算并检查结果。图形界面用于交互建模，命令行和 Python SDK 可用于批处理。

**0.2.0+38.u1 · 研究预览版**　[许可证](LICENSE) · [第三方组件](THIRD_PARTY.md) · [最小验证](tests/test_preview.py)

## 从一个水分子开始

在解压或克隆后的项目根目录运行。需要 Python 3.10 或更新版本。推荐使用独立环境。Linux 用户若系统命令是 `python3`，请用它创建环境。

```bash
python -m venv .venv
```

Linux 下运行 `source .venv/bin/activate`。Windows PowerShell 下运行 `.\.venv\Scripts\Activate.ps1`。激活后安装项目。

```bash
python -m pip install .
python -m molviz --version
python -m molviz info examples/05-render-png/input/water.xyz
python -m molviz render examples/05-render-png/input/water.xyz -o water.png
```

打开 `water.png` 查看结果。以上示例可用 CPU 运行，无需量化计算后端。从源码根目录运行以下命令打开图形界面，需有 Tk 和可用的桌面环境。

```bash
python run.py examples/05-render-png/input/water.xyz
```

在安装后的任意目录可用 `python -m molviz --help` 查看命令，示例文件、图形启动器和测试位于源码仓库。运行 `python -m unittest discover -s tests -v` 可检查基本的渲染、预优化失败保护及参考数据读取。

## 两条可复现的计算路径

**离线参考数据**　对固定四 k 点硅模型重新赋予两个质量，输出六个带稳定性标记的振动模式。该路径使用已计算的力常数，改变质量时不会重新求解电子结构。结果只适用于这一模型和采样。

```bash
python -m molviz pbc-fourk-isotope-reference --masses 28 29 --json
```

**可选 CPU 后端**　请先确认所用平台可安装 PySCF、SciPy 和 geomeTRIC。在有可用后端的环境中安装 `python -m pip install ".[cpu]"`。若后端与主程序分开安装，可设置 `MOLVIZ_PYSCF_PYTHON` 指向后端解释器。为避免沿用已有作业，请为每次试算指定新的作业目录。

```bash
python -m molviz run examples/01-water-sp/input/task.json --jobs-root jobs-water-01
```

该任务请求水分子的 HF/STO-3G 单点能。建议通过 `python -m molviz run --help` 核对后端和作业选项。独立安装的 GPU 环境、外部商业程序和远程服务均未随源码提供。

## 如何判断结果

- UFF 预优化可用于整理几何。未达到收敛条件时不自动写回。含冻结坐标时要区分自由坐标与全体系梯度。即使梯度达标，弱相互作用片段的相对取向仍可能改变。
- 检查优化收敛、终态梯度、虚频和计算阶段。单靠程序正常退出无法判断是否到达极小值。
- 高阶相关、激发态、响应与周期计算入口各有适用范围。请逐项核对命令帮助、模型、基组、参考态和采样。不同平台可用的后端和经过验证的方法有差异。
- 如需复现实验，请保存输入、版本、后端环境、原始日志及结果文件，并记录拒绝或未收敛的情况。此版本不提供跨平台全方法精度保证。

## 数据与协作

项目开发过程使用了 AI 工具辅助编写、调试和测试代码。使用可选的外部 AI 功能前，请确认服务地址、模型和允许发送的数据。请勿提交含密钥、私人结构、个人路径或未获授权计算结果的文件。提交问题时建议附上脱敏的最小示例、平台、复现命令和预期结果。

MolViz 项目内容采用 [Apache License 2.0](LICENSE)。第三方软件保留各自的许可与使用条件。
## 导出分子轨道图片

使用含原子坐标和单个分子轨道波函数的 CUBE 文件。在源码目录或安装环境运行以下命令，输出路径应为新文件。

```bash
python -m molviz.orbital_png HOMO.cube homo.png --iso 0.046 --opacity 0.66 --yaw -10 --pitch -27 --size 1200
```

青色和橙色分别表示波函数的正相与负相。相位可以整体翻转，颜色不代表电荷。等值面阈值与输入标量场同单位，应按数据调整。图形界面默认不透明度为 0.45，以上导出示例用 0.66。相机按原子构型取景，弥散轨道可能超出画幅。

## 内置 AI 助手

在 AI 设置里选择模型和思考强度。“服务商默认”保持原有请求格式。DeepSeek 官方接口可选关闭、低、高、最大，其他 Chat Completions 兼容接口可选关闭、最低、低、中、高、极高。每个模型支持的档位可能不同，连接测试只检查接口可达性。若模型拒绝推理参数，请恢复为服务商默认或使用支持该档位的模型。思考强度不等同于温度或输出长度限制。
