# 实板接线、识别与 JTAG 下载

以连接 FX3 USB 3.0 载板的 VCU118 FPGA 为例。其他板卡可沿用下面的方法，通过板上丝印、接线图和配套 FPGA 设计辨认接口。用户只问某条线或已接好板时，从相应步骤开始。

## 接线和设备识别

安装或移动板间连接器前，按套件说明断开相关电源。对照当前 FPGA 设计所用的扩展接口装好 FX3 载板，核对 CIM 板的连接、供电和上电顺序。插槽或供电方式无法辨认时，请用户提供能看到接口标识的照片或对应接线说明。

| 连接 | 用途和辨认方法 |
| --- | --- |
| 主机 → FPGA 板的 USB-JTAG 口或外接 JTAG 下载器 | 用可传数据的线连接编程主机。Vivado Hardware Manager 应能看到下载器及其链上的目标 FPGA。远程使用时由接线主机提供 `hw_server`。 |
| 推理主机的 USB 3.x 口 → FX3 载板的 USB 数据口 | 使用支持 SuperSpeed 的数据线。运行时通过 FX3 的 Bulk OUT 下发数据，通过 Bulk IN 读回结果。核对协商速率、VID/PID、接口及端点方向。 |
| 推理主机 → CIM 时钟控制器的串口 | 沿 PLL 控制线确认实际的 USB 转串口适配器或板载桥。FPGA 开发板也可能提供控制台串口；有多个端口时，通过设备标识或比较接入适配器前后的列表定位 PLL 端口。 |

在实际运行推理程序的系统中检查 FX3 和 PLL 串口。使用 WSL 或虚拟机时，在来宾系统内核对设备是否已透传；远程 `hw_server` 只提供 JTAG 访问。

- **Linux**：用 `lsusb` 查 FX3，`lsusb -t` 查速率，`lsusb -v -d <VID>:<PID>` 查接口及 Bulk 端点。有多个相同设备时再按总线和设备地址定位。用 `ls -l /dev/serial/by-id/` 将适配器映射到 tty；没有此目录时可在装好 wheel 的环境中用 `uv run python -m serial.tools.list_ports -v`。若已枚举但应用打不开，检查 libusb 对应设备节点和 tty 节点的用户权限与占用，释放正在访问接口的工具。
- **Windows**：用设备管理器查看 FX3 的硬件 ID 和驱动（项目 USB 运行时使用 CyUSB3），用 USBView 或已有的 Cypress Control Center 查看接口、速率和端点。在“端口 (COM 和 LPT)”中查 PLL 适配器当前的 COM 号，也可在 Windows PowerShell 中用 `Get-PnpDevice -PresentOnly -Class Ports`。运行推理前释放占用接口的 USB 工具和串口终端。
- **运行模型**：在支持 USB 的 wheel 环境中按 [USB 与 PLL 配置](python-api.md#usb-与-pll-配置)填写现场参数。自动设钟时将识别到的端口传给 `pll_port`，运行时采用 9600、8N1，首次设钟检查回显。使用预先设好的时钟时可省略串口。需要验证推理时，用[首次运行的小模型](install.md)选择 `runtime="usb"`，核对参考输出并检查最近一次 `dispatch_count > 0`。

## JTAG 下载

在 AMD 下载页的 **Vivado Lab Solutions** 下选择 **Vivado Lab Edition**，安装适用的线缆驱动。在 Lab 命令环境启动 `vivado_lab`。若用户已打开 Hardware Manager，复用其服务地址，下载前让当前推理或采集结束。找不到 target 时，先检查编程主机、供电、JTAG 线、驱动和权限。[AMD 下载页](https://www.amd.com/en/support/downloads/adaptive-socs-and-fpgas/development-tools.html) · [线缆驱动](https://docs.amd.com/r/en-US/ug973-vivado-release-notes-install-license/Install-Cable-Drivers)

仅下载 bit 需要 JTAG 和已供电的 FPGA，FX3 与 PLL 串口可以稍后识别。用户要求“下载 bit”时，Agent 可直接运行[下载脚本](../scripts/jtag_bit.tcl)。在 Vivado 客户端主机的工作目录运行，脚本与比特流的路径均以这台主机为准。按所用终端选择下面一组，逐条执行：先列出 TARGET，再用选定的 TARGET 列出 DEVICE，最后用两个实际标识下载比特流。多块板同时连接时，将线缆标识与用户的目标板对应。选择适用于这套连接的 CIM 桥接镜像，同名文件也可能用于回环测试。

**Linux shell**。在 Vivado Lab 环境中用 `command -v vivado_lab` 找到启动程序。若未加入 PATH，将第一行改为指向实际安装目录下的 `bin/vivado_lab`。替换脚本和 bit 文件路径。

```sh
lab=vivado_lab
script='/path/to/cim22-user-guide/scripts/jtag_bit.tcl'
bit='/path/to/CIM bridge.bit'
"$lab" -mode batch -source "$script" -tclargs "localhost:3121"
"$lab" -mode batch -source "$script" -tclargs "localhost:3121" "<TARGET>"
"$lab" -mode batch -source "$script" -tclargs "localhost:3121" "<TARGET>" "<DEVICE>" "$bit"
```

**Windows PowerShell**。在已配置 Vivado Lab 的终端中查找启动程序。若命令不在 PATH，将 `$lab` 设为安装目录中实际启动文件的完整路径，例如 `bin\vivado_lab.bat`。用 `&` 调用，把各路径作为独立参数传入。

```powershell
$lab = (Get-Command vivado_lab -CommandType Application -ErrorAction Stop).Source
$scriptPath = 'C:/path/to/cim22-user-guide/scripts/jtag_bit.tcl'
$bit = 'C:/path/to/CIM bridge.bit'
& $lab -mode batch -source $scriptPath -tclargs 'localhost:3121'
& $lab -mode batch -source $scriptPath -tclargs 'localhost:3121' '<TARGET>'
& $lab -mode batch -source $scriptPath -tclargs 'localhost:3121' '<TARGET>' '<DEVICE>' $bit
```

本机服务常用 `localhost:3121`。用户偏好图形界面时，在 Hardware Manager 中选 **Open Target → Auto Connect**，核对器件，点 **Program Device**，选择同一份 `.bit` 并查看完成状态。报告实际镜像、目标和结果。需要 ILA 观测时，关联与该镜像同一次实现生成的 `.ltx` 即可。

要让设备掉电后自动加载镜像，见[生成 MCS 或写入板载 Flash](flash.md)。
