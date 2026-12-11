# 安装 wheel 并编译第一个模型

在用户已有的 uv 应用环境中安装 CIM22 及其依赖。确认应用使用 Python 3.12，
并准备模型链接工具。

| 平台         | 环境要求                                                                        |
| ------------ | ------------------------------------------------------------------------------- |
| Linux x86-64 | glibc >= 2.28；`cc` 可执行文件及系统 C 运行库开发文件，GCC 或 Clang 均可      |
| Windows x64  | 安装 Visual Studio Build Tools 的 MSVC x64 工具和 Windows SDK，可从普通 PowerShell 启动 |

wheel 包含原生编译器和运行库；模型编译最后仍需调用系统 C 工具链链接模型动态库。
Linux 若没有 `cc` 但已安装 GCC/Clang，可设置 `CIM22_CC=gcc` 或
`CIM22_CC=clang`。

### Windows x64 的模型链接依赖

1. 使用 **64 位 CPython 3.12** 和 `win_amd64` wheel。
2. 打开 **Visual Studio Installer → 修改 → 使用 C++ 的桌面开发**，选中 **MSVC x64/x86 C++ 生成工具** 和一个 **Windows 10 SDK 或 Windows 11 SDK**。Visual Studio IDE 和独立的 Build Tools 均可。本项目已在 VS 2022 Build Tools 上验证。详见 [Microsoft 命令行工具安装说明](https://learn.microsoft.com/en-us/cpp/build/building-on-the-command-line)。
3. 在普通 PowerShell 或 CMD 中启动 Python 或 `cim22-web`。三个框架的仿真都会在本机链接模型 DLL。CIM22 优先复用已配置的 x64 工具链，否则通过 Installer 附带的 `vswhere.exe` 查询安装位置，按从新到旧的顺序尝试。安装目录可自定义。详见 [Microsoft 的 VS 实例发现说明](https://github.com/microsoft/vswhere/wiki/Find-VC)。

首次自动选择工具链时，CIM22 在临时目录链接一个最小 x64 DLL。同一进程、相同环境下的后续编译复用成功结果。如果没有可用工具链，错误消息会列出已尝试的安装位置。在 Installer 中补齐组件后可重试；更新正在使用的工具链后重新启动工作台。设置 `CIM22_CC` 会使用指定的编译器驱动及调用方环境；在 Windows 上该驱动须兼容 `cl.exe` 的命令行参数，并能访问匹配的 x64 链接器、MSVC 和 SDK 库。

## 准备 wheel

1. 从 [Build wheels 的成功运行](https://github.com/PAICookers/mlir-cim22/actions/workflows/wheels.yml)
   下载本平台的 `mlir_cim22-*.whl`，记录运行提交。
   Linux 选择 `manylinux_2_28_x86_64`，Windows 选择 `win_amd64`。
2. 为 `torch-mlir` 选择与当前平台匹配的 CPython 3.12 wheel。已有本地文件时使用其路径；由 uv 下载时使用表中的 GitHub 链接。

   | 平台 | torch-mlir wheel |
   | --- | --- |
   | Linux x86-64 | [torch_mlir-20261101-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl](https://github.com/llvm/torch-mlir/releases/download/v20261101/torch_mlir-20261101-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl) |
   | Windows x64 | [torch_mlir-20261101-cp312-abi3-win_amd64.whl](https://github.com/llvm/torch-mlir/releases/download/v20261101/torch_mlir-20261101-cp312-abi3-win_amd64.whl) |

保留实际文件名，将命令中的 `<torch-mlir-wheel>` 和 `<cim22-wheel>` 分别换成
文件名中 `.whl` 前的部分，并按实际存放位置替换路径。

### 可选：校验完整性

需要核对下载完整性时，从同一次构建下载 CIM22 wheel 对应的 `.whl.sha256`，
与 wheel 放在一起。在该目录下，Linux 用
`sha256sum --check "<cim22-wheel>.whl.sha256"` 校验。Windows PowerShell 用
`Get-FileHash -Algorithm SHA256 "<cim22-wheel>.whl"` 计算摘要，与校验文件中的
第一列比较。

## 用 uv 安装 torch-mlir

`torch-mlir` 有两种 wheel 来源：本地文件和 GitHub Release。源码仓库的锁文件已按平台指定 GitHub 地址；在自己的应用工程中，可以用 `uv add` 登记所选来源。

### 在源码仓库中安装 torch-mlir

在源码仓库的 `python/` 目录执行以下两种方式之一。两种方式都为 Python 3.12
同步 Web、TensorFlow 和 JAX 依赖，并跳过开发依赖和 `mlir-cim22` 本身。

**已有本地 wheel。** 先按现有 `uv.lock` 安装其余依赖，再把当前平台的
`torch-mlir` wheel 装入同一环境。将第二条命令中的路径换成实际文件路径。

```sh
uv sync --python 3.12 --frozen --no-install-project --no-install-package torch-mlir --extra web --extra tensorflow --extra jax --no-dev
uv pip install --python .venv --no-deps "./wheels/<torch-mlir-wheel>.whl"
```

`--no-install-package torch-mlir` 只跳过该包的安装，其依赖仍由第一条命令同步。
`--frozen` 直接使用现有锁文件，避免校验时因缺少缓存而访问 GitHub 获取
`torch-mlir` 元数据。新环境中的其他依赖仍可能需要下载。

**由 uv 从 GitHub 安装。** 锁文件已记录 Linux 和 Windows 各自的 wheel URL。
让 `torch-mlir` 参与同步，uv 会选择当前平台的 wheel，缓存未命中时从 GitHub 下载。

```sh
uv sync --python 3.12 --locked --no-install-project --extra web --extra tensorflow --extra jax --no-dev
```

这里的 `--locked` 会检查 `uv.lock` 与 `pyproject.toml` 是否一致。若直接信任
已有锁文件，也可以换成 `--frozen`，wheel 来源相同。

### 安装到现有应用环境

在用户自己的应用工程目录执行以下命令。`uv add` 将两个预编译 wheel
登记为应用依赖，并安装到应用已有的工程环境。

已有符合 `torch>=2.14,<3` 的 PyTorch 可直接使用。若缺少 PyTorch 且应用需要
CPU 版本，可执行以下命令。已有不兼容版本时，先按应用自身的依赖约束调整。

```sh
uv add --index pytorch-cpu=https://download.pytorch.org/whl/cpu "torch>=2.14,<3"
```

已有本地 `torch-mlir` wheel 时，使用文件路径：

```sh
uv add "./wheels/<torch-mlir-wheel>.whl" "./wheels/<cim22-wheel>.whl"
```

由 uv 从 GitHub 下载时，将 `<torch-mlir-wheel-url>` 替换为[平台表](#准备-wheel)中对应 wheel 的完整链接：

```sh
uv add "<torch-mlir-wheel-url>" "./wheels/<cim22-wheel>.whl"
```

任选一种方式安装后，检查应用环境的依赖：

```sh
uv run uv pip check
```

应用的 `pyproject.toml` 和 `uv.lock` 会记录所选的路径或 URL。通过路径安装的 wheel 需保留在原位置，供后续 `uv run` 或 `uv sync` 使用。Web、JAX 或 TensorFlow 应用按
对应小节选择 extra。

安装 `tensorflow` extra 会由 TensorFlow 自动带入 `ml_dtypes`。仅使用
PyTorch 时，torch-mlir `20261101` 的基础 wheel 将该包作为可选支持。
如果模型含 BF16 常量，且 torch-mlir 提示缺少该包，可运行
`uv add ml_dtypes` 补装。CIM22 对 FP32 模型在编译器内部进行的
BF16 降低可直接使用。

本项目 wheel CI 使用 `torch==2.14.1+cpu`。Linux 最小模型编译也已实测
`torch==2.15.0+cpu`；其余版本和模型组合以实际编译结果为准。

## 检查 SDK 安装与用法

在应用环境中运行以下命令。

```sh
uv run cim22 --info
uv run cim22 --help
```

用 `--info` 确认解释器和模块路径指向应用环境。编译选项见
[Python 接口](python-api.md#编译选项)。

## 编译模型

将下面的完整程序保存为 `compile_model.py`：

```python
import torch
from torch import nn

torch.manual_seed(42)
model = nn.Sequential(nn.Linear(64, 16), nn.ReLU()).cpu().eval()
inputs = torch.ones(1, 64)

with torch.inference_mode():
    reference = model(inputs)
    compiled = torch.compile(
        model,
        backend="cim22",
        fullgraph=True,
        dynamic=False,
        options={
            "runtime": "simulator",
            "artifact_dir": "artifacts/linear",
            "debug_dir": "artifacts/linear-ir",
        },
    )
    output = compiled(inputs)
    torch.testing.assert_close(output, reference, rtol=0.05, atol=0.05)

print("Output shape:", tuple(output.shape))
print("Matches PyTorch reference")
```

运行：

```sh
uv run python compile_model.py
```

成功时打印：

```text
Output shape: (1, 16)
Matches PyTorch reference
```

首次调用 `compiled(inputs)` 才捕获、编译并加载模型；之后相同静态特化可复用。
`artifacts/linear/` 保存 `graph-<id>.so`（Linux）或 `graph-<id>.dll`（Windows）；
`artifacts/linear-ir/graph-<id>/` 保存 `model.linalg.mlir`、`model.packet.mlir`
和目标文件。

将 `model` 和 `inputs` 替换为自己的推理模型与样本即可沿用此入口。模型应处于
`eval()` 状态，输入为连续 CPU Tensor；使用 `fullgraph=True, dynamic=False`
捕获静态图。浮点 CIM 计算存在数值误差，比较容差应按模型要求选择。
更多约束见 [接口契约](python-api.md#接口契约)，部分层编译见 [按模块名选择 CIM 执行](python-api.md#按模块名选择-cim-执行)。

`runtime="simulator"` 在 CPU 上模拟 CIM 计算，不需要板卡。首次上板先按[实板接线与设备识别](board-setup.md)准备硬件。连接好后改为
`runtime="usb"`，并按 [USB 与 PLL 配置](python-api.md#usb-与-pll-配置)传入 `UsbConfig`。
未显式指定 `runtime` 时默认为 `usb`。

## 可选：框架依赖与仓库示例

TensorFlow 应用在同一个环境中追加安装项目 wheel 的 `tensorflow` extra：

```sh
uv add "./wheels/<cim22-wheel>.whl[tensorflow]"
```

JAX 应用安装同一 wheel 的 `jax` extra（`uv add "./wheels/<cim22-wheel>.whl[jax]"`），其中包含导出和参考推理所需的依赖。见 [JAX 接口](python-api.md#jax-接口)。

[TensorFlow 接口](python-api.md#tensorflow-接口)给出了自己的程序中可用的完整示例。
仓库的示例脚本不随 wheel 安装，请选用项目 wheel 对应提交的脚本。在应用目录运行，并将下面的路径替换为实际路径：

```sh
uv run python "<仓库目录>/python/examples/torch_compile.py"
uv run python "<仓库目录>/python/examples/tensorflow_compile.py"
uv run python "<仓库目录>/python/examples/jax_compile.py" --runtime simulator
```
