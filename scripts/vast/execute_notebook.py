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

    def save() -> None:
        partial = output.with_name(output.name + ".partial")
        nbformat.write(nb, partial)
        os.replace(partial, output)

    def label(index: int) -> str:
        return f"cell {code_cells.index(index) + 1}/{total}"

    def on_start(cell, cell_index: int) -> None:
        if cell.cell_type != "code":  # nbclient calls the hooks for markdown cells too
            return
        started[cell_index] = time.monotonic()
        first = next((line for line in cell.source.splitlines() if line.strip()), "")
        log.info("%s start: %s", label(cell_index), first[:120])

    def on_executed(cell, cell_index: int, execute_reply) -> None:
        if cell.cell_type != "code":
            return
        seconds = time.monotonic() - started.get(cell_index, time.monotonic())
        status = "ok" if execute_reply["content"]["status"] == "ok" else "FAILED"
        log.info("%s %s %.1f s", label(cell_index), status, seconds)
        save()

    client = NotebookClient(
        nb, kernel_name="python3", timeout=None, startup_timeout=60, record_timing=True,
        resources={"metadata": {"path": str(source.resolve().parent)}},  # the kernel's cwd, as under nbconvert
        on_cell_start=on_start, on_cell_executed=on_executed,
    )
    log.info("executing %s -> %s", source, output)
    try:
        client.execute()
    except CellExecutionError as error:
        log.error("run stopped:\n%s", error)
        return 1
    except Exception:
        log.exception("run stopped outside a cell")
        return 1
    else:
        log.info("run finished")
        return 0
    finally:
        save()
        for logger in loggers:
            logger.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: execute_notebook.py SOURCE.ipynb OUTPUT.ipynb LOG")
    raise SystemExit(execute(*(Path(arg) for arg in sys.argv[1:])))
