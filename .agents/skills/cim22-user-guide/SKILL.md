---
name: cim22-user-guide
description: 帮助用户安装 mlir-cim22 预编译 wheel，接入 PyTorch、TensorFlow 或 JAX 推理模型，或使用 CIM22 本地 Web 工作台和固定 DVS 应用。也可指导 FPGA 接线、FX3 USB 和 PLL 串口识别，通过 JTAG 下载 bit，按需生成 MCS 或烧写板载 Flash。
---

# 安装和使用 CIM22

按用户当前任务选一份指南。给出命令时，按实际运行该工具的主机系统和终端选择写法；远程 JTAG 服务、Vivado 客户端和推理程序可以分别运行在不同主机。独立应用使用预编译 wheel；仅在用户需要修改源码或自行构建原生组件时转到仓库的 `docs/BUILDING.md`。

- **首次安装或编译失败**。按[安装与首次运行](references/install.md)选择平台 wheel，在用户自己的 uv 工程中用 `uv add` 安装，并用 `uv run` 运行示例。下载后可选做 SHA-256 校验。wheel 自带编译器，模型链接仍需系统 C 工具链。首次调用 `torch.compile` 返回的模型时触发编译，可用指南中的静态模型核对输出及生成的模型文件。
- **首次上板、接线、找 USB 或串口**。按[实板接线与设备识别](references/board-setup.md#接线和设备识别)辨认 JTAG、FX3 数据口和 PLL 串口。
- **下载 bit、配置 FPGA**。按 [JTAG 下载](references/board-setup.md#jtag-下载)选择已确认的目标器件，由 Agent 通过 Vivado Lab 将比特流临时加载到 FPGA。
- **转 MCS、固化或上电自启**。仅需文件时走[生成 MCS](references/flash.md#生成-mcs)；要把已有的 MCS 写入板卡时走[写入板载 Flash](references/flash.md#写入板载-flash)。结合上下文判断用户要哪一步，只就缺失的现场信息提问。
- **接入自己的模型**。按 [Python 接口](references/python-api.md)选择 PyTorch 整图、TensorFlow 静态签名或 JAX 静态函数。PyTorch 选层时，[用 `named_modules()` 查找模块路径并传入 `options["cim_layers"]`](references/python-api.md#按模块名选择-cim-执行)。无板卡时显式选 `runtime="simulator"`，Python 编译默认使用 USB。用原框架输出核对数值，用 `compilation_report` 查看 PyTorch 最近一次推理的 CIM 调用次数。
- **启动工作台或运行固定 DVS 模型**。按 [Web 与 DVS 使用指南](references/web.md)准备对应的资源目录。PyTorch、TensorFlow 和 JAX 页面默认仿真，DVS 的编译预热会访问实板。用户自有网络的分层执行走 Python 接口。

用户选择实板时，使用其板卡实际的设备、端点、时钟和等待参数。报告验证结果时写明执行的是 CPU 参考、CIM 仿真还是 USB 板卡，并注明实际检查过的模型或样本。
