# 生成 MCS 或写入板载 Flash

根据用户当前要做的事选择一节。“转 MCS”可以离线完成；“把已有的 MCS 写进板子”直接从写入开始。若用户只说“固化”且意图不清，问：“你想先得到镜像文件，还是也要把它写入这块板，让它上电自启？”

## 生成 MCS

1. 确定输入 `.bit`、输出位置以及启动布局要求的 Flash 接口、容量与镜像起始地址。优先从已有配置、板卡资料或 FPGA 工程读取，并核对与这份 bit 的关联。如果只知道 FPGA 型号，告诉用户还缺哪一项，例如“我找到了 bit，能提供这块板的 Flash 布局或之前生成 MCS 的命令吗？”
2. 在支持目标器件的 Vivado **Tcl Console** 或 Tcl 批处理脚本中使用 `write_cfgmem`。Windows 和 Linux 共用以下 Tcl 写法。文件路径以运行 Vivado 的主机为准，可用大括号保留空格，如 Windows 的 `set bitfile {C:/Images/CIM bridge.bit}` 或 Linux 的 `set bitfile {/home/user/Images/CIM bridge.bit}`。下例中的变量由实际布局提供，`size_mbytes` 是接口对应的容量（MB），`start_addr` 是字节地址。示例采用向高地址装载单个镜像；多镜像或双片布局沿用其既有映射和输出文件顺序。为输出选择新的文件名。

   ```tcl
   write_cfgmem -format mcs -interface $flash_interface -size $size_mbytes \
       -loadbit [list up $start_addr $bitfile] -file $output_mcs
   ```

3. 检查命令成功和本次输出的文件，向用户报告实际路径、接口和装载地址，到此完成生成请求。若工具报告 `Unsupported part`，反馈具体器件与错误，可换到具备器件支持的 Vivado 安装中生成；用户已有匹配的 MCS 时可直接使用。[AMD write_cfgmem 参考](https://docs.amd.com/r/en-US/ug835-vivado-tcl-commands/write_cfgmem)

## 写入板载 Flash

先从现有镜像说明和板卡资料核对目标 JTAG 器件、Flash 型号、接口、启动地址及允许覆盖的扇区范围。器件选择可用 Vivado 的配置存储器清单核对，该清单列的是工具支持的型号。若只能通过现场辨认，请用户提供 Flash 型号、板卡照片或启动配置中能解决疑问的一项。若写入可能覆盖已有启动镜像或其他数据，而允许覆盖的范围尚不明确，指出具体范围并在擦除前请用户确认。

1. 通过 [JTAG](board-setup.md#jtag-下载) 连接并选中目标 FPGA（可用前两条命令枚举目标和器件）。已有 MCS 可直接进入配置存储器操作。在 Hardware Manager 中对该 FPGA 选择 **Add Configuration Memory Device**，匹配实际 Flash，再选 **Program Configuration Memory Device**。已有配置存储器对象时核对后复用。
2. 选择已有的、与目标布局匹配的 MCS；若有多个文件，按镜像映射选择各器件对应的文件。核对擦写范围，执行所需擦除、编程和 **Verify**。Agent 使用 Tcl 时，对应入口为 `create_hw_cfgmem` 和 `program_hw_cfgmem`，按所选器件完成 Vivado 要求的间接编程设置。出现校验错误时报告失败阶段和工具消息。
3. 用户要验证上电自启时，根据该板的启动说明核对启动源，请现场用户在合适时机重新上电。从 Flash 启动后直接检查配置完成状态，若还要验证 CIM 功能，再运行一次 USB 小模型。分别报告 Flash 校验结果和实际观察到的自启动结果。[AMD 配置存储器烧写说明](https://docs.amd.com/r/2025.1-English/ug908-vivado-programming-debugging/Programming-a-Configuration-Memory-Device?contentId=lcWS5RpslrzHB1wty9wAKg)
