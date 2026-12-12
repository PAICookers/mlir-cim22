"""Parse the USB fields shared by local Web execution tasks."""

from math import isfinite

from serial.tools import list_ports

from cim22.runtime import CIMTimingConfig, UsbConfig


def board_form_fields(fields: object) -> dict[str, object]:
    """Normalize new Web submissions; stored tasks keep their original values."""
    if not isinstance(fields, dict):
        raise ValueError("usb_config 必须是 JSON 对象")
    values = dict(fields)
    if (port := values.get("pll_port")) is not None:
        if not isinstance(port, str):
            raise ValueError("PLL 串口必须是设备名")
        values["pll_port"] = port.strip() or None
    if (frequency := values.get("clock_frequency_mhz")) is not None:
        try:
            frequency = int(str(frequency))
        except ValueError as error:
            raise ValueError("目标频率必须为正整数") from error
        if frequency < 1:
            raise ValueError("目标频率必须为正整数")
        values["clock_frequency_mhz"] = frequency
    return values


def resolve_board_usb(fields: dict[str, object]) -> dict[str, object]:
    """Resolve the PLL port of a validated config when acquiring the board."""
    port = fields.get("pll_port")
    if isinstance(port, str) and port.strip():
        return {**fields, "pll_port": port.strip()}
    try:
        candidates = sorted(
            {
                p.device
                for p in list_ports.comports()
                if (p.vid, p.pid) == (0x1A86, 0x7523)
            }
        )
    except OSError as error:
        raise ValueError(
            f"无法枚举 PLL 串口，请检查驱动或填写 PLL 串口：{error}"
        ) from error
    if not candidates:
        raise ValueError(
            "未发现板卡的 CH340 PLL 串口，请检查连接或填写 PLL 串口"
        )
    if len(candidates) > 1:
        raise ValueError(
            f"发现多个 CH340 串口，请填写板卡使用的 PLL 串口：{', '.join(candidates)}"
        )
    return {**fields, "pll_port": candidates[0]}


def parse_usb_config(fields: object) -> UsbConfig:
    """Validate JSON transport/timing fields without opening the board."""
    if not isinstance(fields, dict):
        raise ValueError("usb_config 必须是 JSON 对象")
    values = dict(fields)
    timing = values.get("timing")
    if timing is not None and not isinstance(timing, dict):
        raise ValueError("usb_config.timing 必须是 JSON 对象")
    # Web forms use the flat pll_port/clock_frequency_mhz interface.
    if values.get("pll") is not None:
        raise ValueError("请使用 pll_port 和 clock_frequency_mhz 配置板卡时钟")
    try:
        frequency = values.get("clock_frequency_mhz")
        if frequency is not None and (
            type(frequency) not in (int, float)
            or not isfinite(frequency)
            or frequency <= 0
        ):
            raise ValueError("目标频率必须为大于 0 的有限数值")
        if timing is not None:
            values["timing"] = CIMTimingConfig(**timing)
        return UsbConfig(**values)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"板卡配置无效：{error}") from error
