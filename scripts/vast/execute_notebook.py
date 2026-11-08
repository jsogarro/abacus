#!/usr/bin/env python3
"""Execute a notebook inside the GPU runtime, saving it after every cell and logging each cell's time.

nbconvert writes nothing when a cell fails, so a failure hours into a run used to lose the executed
notebook and every cell timing. This runner always leaves the notebook as far as it got, with
nbclient's per-cell start and end times in ``metadata.execution``, plus a plain log to ``tail -f``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import signal
import sys
import time


def execute(source: Path, output: Path, log_path: Path) -> int:
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    log = logging.getLogger("abacus.notebook")
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    loggers = [logging.getLogger(name) for name in ("abacus.notebook", "traitlets", "nbclient")]
    for logger in loggers:  # nbclient logs kernel start, death and timeouts
        logger.addHandler(handler)

    nb = nbformat.read(source, as_version=4)
    code_cells = [i for i, cell in enumerate(nb.cells) if cell.cell_type == "code"]
    total, started = len(code_cells), {}
    in_flight: list[int] = []  # the cell the kernel is running, if any

    def save() -> None:
        partial = output.with_name(output.name + ".partial")
        nbformat.write(nb, partial)
        os.replace(partial, output)

    def label(index: int) -> str:
        return f"cell {code_cells.index(index) + 1}/{total}"

    def on_start(cell, cell_index: int) -> None:
        # nbclient installs its own SIGTERM handler while the kernel runs and restores SIG_DFL when it
        # exits, replacing ours, so claim SIGTERM again once the kernel is up.
        signal.signal(signal.SIGTERM, on_sigterm)
        if cell.cell_type != "code":  # nbclient calls the hooks for markdown cells too
            return
        skipped = "empty" if not cell.source.strip() else (
            "tagged skip-execution" if "skip-execution" in cell.metadata.get("tags", []) else "")
        if skipped:  # nbclient calls this hook for cells it then never runs, so there is no end line
            log.info("%s skipped (%s)", label(cell_index), skipped)
            return
        started[cell_index] = time.monotonic()
        in_flight[:] = [cell_index]
        first = next((line for line in cell.source.splitlines() if line.strip()), "")
        log.info("%s start: %s", label(cell_index), first[:120])

    def on_executed(cell, cell_index: int, execute_reply) -> None:
        if cell.cell_type != "code":
            return
        in_flight.clear()
        seconds = time.monotonic() - started.get(cell_index, time.monotonic())
        status = "ok" if execute_reply["content"]["status"] == "ok" else "FAILED"
        log.info("%s %s %.1f s", label(cell_index), status, seconds)
        save()

    client = NotebookClient(
        nb, kernel_name="python3", timeout=None, startup_timeout=60, record_timing=True,
        resources={"metadata": {"path": str(source.resolve().parent)}},  # the kernel's cwd, as under nbconvert
        on_cell_start=on_start, on_cell_executed=on_executed,
    )
    def on_sigterm(signum, frame) -> None:
        # `docker stop`. Raising SystemExit here would unwind through nbclient's kernel cleanup, which
        # fails on a half-torn-down client, so save what the kernel has produced and leave directly.
        save()
        log.error("received SIGTERM; saved the notebook as far as it got and stopped")
        logging.shutdown()
        os._exit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, on_sigterm)
    log.info("executing %s -> %s", source, output)
    try:
        client.execute()
    except CellExecutionError as error:
        log.error("run stopped:\n%s", error)
        return 1
    except Exception:
        # A kernel that dies mid-cell raises from the wait for that cell's reply.
        where = label(in_flight[0]) if in_flight else "outside a cell"
        log.exception("run stopped %s", f"inside {where}" if in_flight else where)
        return 1
    else:
        log.info("run finished")
        return 0
    finally:
        save()
        signal.signal(signal.SIGTERM, previous_handler)
        for logger in loggers:
            logger.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: execute_notebook.py SOURCE.ipynb OUTPUT.ipynb LOG")
    raise SystemExit(execute(*(Path(arg) for arg in sys.argv[1:])))
