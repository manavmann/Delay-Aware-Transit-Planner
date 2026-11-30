"""Execute a notebook's code cells and write a standalone HTML copy with their outputs.

The cells run in one namespace, in order, as tests/test_notebook.py runs them (no Jupyter needed):
printed output and every figure shown with plt.show() are captured per cell, and an exception is
recorded and execution continues, as in a notebook. The .ipynb file is only read, never changed.

    python scripts/report/notebook_html.py NOTEBOOK DATA_ROOT OUT_HTML

DATA_ROOT is passed to the notebook as TRANSIT_DATA_ROOT. Exit status 1 if any cell failed.
"""

from __future__ import annotations

import base64
import contextlib
import html
import io
import json
import os
import re
import sys
import traceback
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass
class Cell:
    """One notebook cell and, for code cells, what running it produced."""

    kind: str  # "markdown" or "code"
    source: str
    stdout: str = ""
    figures: list[str] = field(default_factory=list)  # base64 PNGs
    error: str | None = None


def _inline(text: str) -> str:
    """Escape text and render `code`, **bold** and *italic*."""
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)


def md_to_html(text: str) -> str:
    """Render the markdown the notebook uses: headings, paragraphs, bullet lists, inline marks."""
    out: list[str] = []
    para: list[str] = []
    items: list[str] = []

    def flush() -> None:
        if para:
            out.append("<p>" + _inline(" ".join(para)) + "</p>")
            para.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{_inline(i)}</li>" for i in items) + "</ul>")
            items.clear()

    for line in text.splitlines():
        heading = re.match(r"^(#{1,6})\s+(.*)", line)
        if heading:
            flush()
            n = len(heading.group(1))
            out.append(f"<h{n}>{_inline(heading.group(2))}</h{n}>")
        elif re.match(r"^\s*[-*]\s+", line):
            if para:
                flush()
            items.append(re.sub(r"^\s*[-*]\s+", "", line))
        elif not line.strip():
            flush()
        elif items:
            items[-1] += " " + line.strip()
        else:
            para.append(line.strip())
    flush()
    return "\n".join(out)


def _grab_figures() -> list[str]:
    """Return every open figure as a base64 PNG and close them all."""
    images = []
    for num in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(num).savefig(buf, format="png", dpi=110, bbox_inches="tight")
        images.append(base64.b64encode(buf.getvalue()).decode())
    plt.close("all")
    return images


def execute(notebook: Path, data_root: str) -> list[Cell]:
    """Run the notebook's code cells in one namespace from the notebook's folder, with
    TRANSIT_DATA_ROOT=data_root; return every cell with its captured output."""
    nb = json.loads(Path(notebook).read_text(encoding="utf-8"))
    old_cwd, old_env, old_show = os.getcwd(), os.environ.get("TRANSIT_DATA_ROOT"), plt.show
    shown: list[str] = []
    plt.show = lambda *a, **k: shown.extend(_grab_figures())
    os.environ["TRANSIT_DATA_ROOT"] = str(data_root)
    os.chdir(Path(notebook).parent)
    cells: list[Cell] = []
    namespace: dict = {"__name__": "__main__"}
    try:
        for i, raw in enumerate(nb["cells"]):
            cell = Cell(raw["cell_type"], "".join(raw["source"]))
            cells.append(cell)
            if cell.kind != "code":
                continue
            stdout = io.StringIO()
            shown.clear()
            with contextlib.redirect_stdout(stdout), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                try:
                    exec(compile(cell.source, f"{Path(notebook).name} cell {i}", "exec"), namespace)
                except BaseException:  # noqa: B036 - a notebook also shows SystemExit
                    cell.error = traceback.format_exc()
            cell.stdout = stdout.getvalue()
            cell.figures = [*shown, *_grab_figures()]
    finally:
        plt.show = old_show
        os.chdir(old_cwd)
        if old_env is None:
            os.environ.pop("TRANSIT_DATA_ROOT", None)
        else:
            os.environ["TRANSIT_DATA_ROOT"] = old_env
    return cells


def render(cells: list[Cell], title: str, note: str) -> str:
    """Return a standalone HTML page for executed cells."""
    parts = []
    n = 0
    for cell in cells:
        if cell.kind == "markdown":
            parts.append(f'<div class="md">{md_to_html(cell.source)}</div>')
            continue
        if cell.kind != "code":
            continue
        n += 1
        block = [
            f'<div class="tag">In [{n}]</div><pre class="src">{html.escape(cell.source)}</pre>'
        ]
        if cell.stdout:
            block.append(f'<pre class="out">{html.escape(cell.stdout)}</pre>')
        block += [
            f'<img src="data:image/png;base64,{b}" alt="cell {n} figure">' for b in cell.figures
        ]
        if cell.error:
            block.append(f'<pre class="err">{html.escape(cell.error)}</pre>')
        parts.append('<div class="cell">' + "".join(block) + "</div>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --bg:#fff; --fg:#1d1d1f; --muted:#666; --code:#f5f5f7; --line:#ddd; --err:#b00020; }}
body {{ background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,sans-serif;
  max-width:1000px; margin:0 auto; padding:16px; }}
pre {{ overflow-x:auto; white-space:pre; margin:0; padding:8px 10px;
  font:13px/1.4 ui-monospace,Consolas,monospace; }}
pre.src {{ background:var(--code); border:1px solid var(--line); border-radius:4px; }}
.tag {{ color:var(--muted); font-size:12px; margin:14px 0 2px; }}
pre.out {{ border-left:3px solid var(--line); }}
pre.err {{ color:var(--err); border-left:3px solid var(--err); }}
img {{ max-width:100%; display:block; margin:8px 0; }}
code {{ background:var(--code); padding:0 3px; border-radius:3px; }}
.meta {{ color:var(--muted); font-size:13px; }}
</style></head><body>
<p class="meta">{html.escape(note)}</p>
{"".join(parts)}
</body></html>
"""


def main(argv: list[str] | None = None) -> int:
    """Execute the notebook and write the HTML; return 1 if any cell raised."""
    notebook, data_root, out_html = (argv or sys.argv[1:])[:3]
    cells = execute(Path(notebook), data_root)
    code = [c for c in cells if c.kind == "code"]
    errors = sum(c.error is not None for c in code)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    note = (
        f"Executed copy of {Path(notebook).name}, {stamp}, data root {data_root}; "
        f"{len(code)} code cells, {errors} with errors."
    )
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(cells, "EDA notebook", note), encoding="utf-8")
    print(f"wrote {out}: {len(code)} code cells, {errors} with errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
