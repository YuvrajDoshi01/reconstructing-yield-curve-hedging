"""Execute a Jupyter notebook (.ipynb) using jupyter_client / ipykernel (no nbconvert needed).

Stores execution_count, stream stdout/stderr, execute_result, display_data (including PNG/HTML),
and raises RuntimeError on any cell error.
"""

from __future__ import annotations

import queue
import sys
import time
from pathlib import Path

import nbformat
from jupyter_client import KernelManager


def execute_notebook(ipynb_path: str | Path, timeout: int = 300) -> dict:
    path = Path(ipynb_path).resolve()
    nb = nbformat.read(path, as_version=4)

    km = KernelManager(kernel_name="python3")
    km.start_kernel(cwd=str(path.parent))
    kc = km.client()
    kc.start_channels()
    kc.wait_for_ready(timeout=60)

    exec_idx = 0
    errors = []
    t0 = time.time()
    try:
        for i, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            src = cell.source.strip()
            if not src:
                cell.execution_count = None
                cell.outputs = []
                continue
            exec_idx += 1
            msg_id = kc.execute(cell.source, stop_on_error=True)
            outputs = []
            cell_err = None
            while True:
                try:
                    msg = kc.get_iopub_msg(timeout=timeout)
                except queue.Empty:
                    raise TimeoutError(f"Cell {i} in {path.name} timed out after {timeout}s")
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                mtype = msg["header"]["msg_type"]
                content = msg["content"]
                if mtype == "status" and content.get("execution_state") == "idle":
                    break
                elif mtype == "stream":
                    outputs.append(nbformat.v4.new_output("stream", name=content["name"], text=content["text"]))
                elif mtype == "execute_result":
                    outputs.append(nbformat.v4.new_output(
                        "execute_result",
                        data=content["data"],
                        metadata=content.get("metadata", {}),
                        execution_count=exec_idx,
                    ))
                elif mtype == "display_data":
                    outputs.append(nbformat.v4.new_output(
                        "display_data",
                        data=content["data"],
                        metadata=content.get("metadata", {}),
                    ))
                elif mtype == "error":
                    outputs.append(nbformat.v4.new_output(
                        "error",
                        ename=content["ename"],
                        evalue=content["evalue"],
                        traceback=content["traceback"],
                    ))
                    cell_err = f"Cell {i}: {content['ename']}: {content['evalue']}"
            cell.execution_count = exec_idx
            cell.outputs = outputs
            if cell_err:
                errors.append(cell_err)
                break
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)

    nbformat.write(nb, path)
    elapsed = time.time() - t0
    if errors:
        raise RuntimeError(f"Notebook {path.name} FAILED: {errors}")
    return {"notebook": path.name, "code_cells_run": exec_idx, "elapsed_sec": round(elapsed, 2), "status": "OK"}


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        info = execute_notebook(arg)
        print(f"[EXECUTED] {info['notebook']}: {info['code_cells_run']} cells in {info['elapsed_sec']}s -> {info['status']}")
