"""Tests for notebooks/eda.ipynb: no saved outputs, runs on synthetic labels, stops without them."""

import json
import warnings
from datetime import date
from pathlib import Path

import matplotlib
import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "eda.ipynb"


def code_cells() -> list[str]:
    """Return the source of every code cell, in order."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def run_cells(monkeypatch, data_root: Path) -> dict:
    """Execute the code cells in one namespace, as Jupyter would, with the given data root."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setenv("TRANSIT_DATA_ROOT", str(data_root))
    monkeypatch.chdir(REPO / "notebooks")
    namespace: dict = {"__name__": "__main__"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # plt.show() on the Agg backend
            for source in code_cells():
                exec(compile(source, str(NOTEBOOK), "exec"), namespace)
    finally:
        plt.close("all")
    return namespace


def test_notebook_has_no_saved_outputs_or_magics():
    """Committed notebook: every code cell has no outputs and no execution count; plain Python."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert cells
    for c in cells:
        assert c["outputs"] == [] and c["execution_count"] is None
    for source in code_cells():
        assert not any(line.lstrip().startswith(("%", "!")) for line in source.splitlines())
        compile(source, "cell", "exec")


def test_notebook_runs_on_synthetic_labels(data_root, write_labels, monkeypatch, capsys):
    """With labels in the milestone1 train window every cell runs and Figure 1 is written."""
    delays = {("T1", 1): 60, ("T1", 3): 240, ("T1", 7): -30, ("T2", 1): 0, ("T2", 2): 400}
    write_labels(data_root, date(2026, 11, 17), delays)
    write_labels(data_root, date(2026, 11, 18), delays)
    write_labels(data_root, date(2026, 11, 24), delays)  # milestone1 test: must not be read
    ns = run_cells(monkeypatch, data_root)
    assert set(ns["labels"]["service_date"]) == {date(2026, 11, 17), date(2026, 11, 18)}
    assert ns["per_day"].tolist() == [5, 5]
    # 240 s and 400 s are more than 3 min late: 4 of 10 labels.
    assert ns["overall"] == pytest.approx(40.0)
    assert (data_root / "outputs" / "figure1_delay_heatmap.png").is_file()
    assert "milestone1 train window" in capsys.readouterr().out


def test_notebook_stops_with_a_clear_message_without_labels(tmp_path, monkeypatch, capsys):
    """No labels: the first cell prints a clear message and stops the run."""
    with pytest.raises(SystemExit, match="no labels"):
        run_cells(monkeypatch, tmp_path)
    assert "NO LABELS TO EXPLORE" in capsys.readouterr().out
