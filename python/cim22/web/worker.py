"""One long-lived process: compile once, then consume serial run commands."""

import ctypes
import os
import signal
import time
import traceback
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Event
from pathlib import Path
from typing import TYPE_CHECKING

from cim22._pll_serial import _pll_observer, _PLLStatus

from .usb import resolve_board_usb

if TYPE_CHECKING:
    from .engine import DvsEngine

from .storage import (
    Document,
    Result,
    read_json,
    read_rows,
    save_json,
    save_rows,
    validate_config,
)


def worker_main(
    directory: Path,
    commands: Connection,
    cancel: Event,
    parent_pid: int,
    first_action: str,
) -> None:
    """Retain the Dynamo callable; die with the service, not the browser."""
    if os.name != "nt":
        # Linux parent-death signal also covers a killed/crashed API process.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
    # Windows has no prctl equivalent; the manager owns normal child cleanup.
    if os.getppid() != parent_pid:
        return
    with (
        (directory / "worker.log").open(
            "a", encoding="utf-8", buffering=1
        ) as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        if os.name == "posix":
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
        _run_worker(directory, commands, cancel, first_action)


def _run_worker(
    directory: Path, commands: Connection, cancel: Event, first_action: str
) -> None:
    state = read_json(directory / "state.json")

    def update(**changes: object) -> None:
        state.update(changes)
        state["updated_at"] = time.time()
        save_json(directory / "state.json", state)

    try:
        config = read_json(directory / "config.json")
        update(status="validating", error=None)
        validate_config(config)
        update(status="loading")
        from .engine import DvsEngine

        engine = DvsEngine(
            {**config, "usb_config": resolve_board_usb(config["usb_config"])},
            directory,
        )
        clock_setting = engine.usb_config.clock_setting

        def observe_clock(status: _PLLStatus) -> None:
            clock: Document = {"status": status}
            if status == "configured" and clock_setting is not None:
                clock["frequency_mhz"] = clock_setting.actual_frequency_mhz
            update(board_clock=clock)

        token = _pll_observer.set(observe_clock)
        try:
            seconds = engine.compile(lambda phase: update(status=phase))
        finally:
            _pll_observer.reset(token)
        attempts = state.get("compile_attempts", []) + [seconds]
        update(
            status="running"
            if first_action != "compile"
            else "cancelled"
            if cancel.is_set()
            else "ready",
            compile_seconds=seconds,
            compile_attempts=attempts,
            compiled=True,
            **engine.metadata(),
        )
        if first_action != "compile":
            run_samples(directory, config, engine, cancel, update, first_action)
        while True:
            try:
                command = commands.recv()
            except EOFError:
                return
            if command == "close":
                return
            if command not in {"single", "full"}:
                raise ValueError("未知运行命令")
            validate_config(config)
            run_samples(directory, config, engine, cancel, update, command)
    except Exception as error:
        # Process boundary: persist all failures, including third-party model
        # errors, and keep the traceback in the local worker log.
        update(
            status="interrupted",
            error=str(error) or type(error).__name__,
            compiled=False,
        )
        traceback.print_exc()
    finally:
        commands.close()


def run_samples(
    directory: Path,
    config: Document,
    engine: "DvsEngine",
    cancel: Event,
    update: Callable[..., None],
    command: str,
) -> None:
    """Commit complete pairs only; an interrupted pair is retried on resume."""
    rows = read_rows(directory)
    entries = config["samples"]
    for index, row in enumerate(rows):
        if (row["sample"], row["label"]) != (
            entries[index]["path"],
            entries[index]["label"],
        ):
            raise ValueError("保存结果与测试集顺序不符")
    stop = (
        min(len(rows) + 1, len(entries))
        if command == "single"
        else len(entries)
    )
    update(status="running", target=stop, error=None, eta_seconds=None)
    started = time.monotonic()
    initial = len(rows)
    while len(rows) < stop:
        if cancel.is_set():
            update(status="cancelled", eta_seconds=None)
            return
        index = len(rows)
        entry = entries[index]
        sample = engine.load(index)
        original, original_seconds = engine.infer("original", sample)
        cim, cim_seconds = engine.infer("cim", sample)
        rows.append(
            Result(
                index=index,
                sample=entry["path"],
                label=entry["label"],
                original_prediction=original,
                cim_prediction=cim,
                original_correct=original == entry["label"],
                cim_correct=cim == entry["label"],
                original_seconds=original_seconds,
                cim_seconds=cim_seconds,
            )
        )
        save_rows(directory, rows)
        eta = (
            (time.monotonic() - started)
            / (len(rows) - initial)
            * (stop - len(rows))
        )
        update(
            completed=len(rows),
            eta_seconds=eta,
            dispatch_count=engine.dispatch_count,
            numeric_max_abs_error=engine.max_abs_error(),
        )
    update(
        status="completed"
        if len(rows) == len(entries)
        else "cancelled"
        if cancel.is_set()
        else "ready",
        eta_seconds=None,
    )
