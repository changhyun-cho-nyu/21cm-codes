"""Regenerate Fig. 6(a,b) from the authors' binned spectra and published limits.

Run on Engaging with numpy, scipy and matplotlib. This reads the two specified
notebook cells at the audited version and writes one PNG to the requested path.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def checked_cell(cells, index, digest):
    source = "".join(cells[index]["source"])
    if hashlib.sha256(source.encode()).hexdigest() != digest:
        raise ValueError(f"visual_PS.ipynb cell {index} has changed. Review it before regenerating.")
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/orcd/data/mvogelsb/004/chcho"))
    args = parser.parse_args()
    notebook = args.root / "21cm-codes/visual_PS.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    bins = checked_cell(cells, 1, "3e8b70b2d90637ddc53f490f4c55dedbeca8a49edadc9a3a8154fe1084cf4e56")
    figure = checked_cell(cells, 3, "ba5eb7a5cf74a6b020f6a391b0655725acc5777ba989db3c01485805fcc3d0d0")
    figure = figure.replace("/orcd/data/mvogelsb/004/chcho/", str(args.root.resolve()) + "/")
    figure = figure.replace("import pandas as pd\n", "")
    # Preserve the seven survey curves and their shading. Show every limit.
    figure = figure.replace('label="1σ noise floor"', 'label="Survey reference"')
    figure = figure.replace("ax_right_top.set_ylim(1e3, 5e5)", "ax_right_top.set_ylim(225, 5e7)")
    figure = figure.replace("plt.show()", "")
    # These typography settings are established in the notebook's imports cell.
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 14})
    scope = {"np": np}
    exec(compile(bins, str(notebook) + ":1", "exec"), scope)
    exec(compile(figure, str(notebook) + ":3", "exec"), scope)
    axis = scope["ax_right_top"]
    limits = [line for line in axis.lines if line.get_label().startswith(("Nunhokee", "HERA", "Mertens"))]
    if len(limits) != 7 or sum(len(line.get_xdata()) for line in limits) != 52:
        raise ValueError("Expected seven published series and 52 bandpowers.")
    ymin, ymax = axis.get_ylim()
    xmin, xmax = axis.get_xlim()
    for line in limits:
        x, y = line.get_data()
        if min(x) < xmin or max(x) > xmax or min(y) < ymin or max(y) > ymax:
            raise ValueError(f"Clipped upper limit in {line.get_label()}")
    bottom, top = scope["ax_right_bot"], scope["ax_right_top"]
    refs = [series["noise"] for survey in scope["obs_datasets"].values() for series in survey["redshifts"]]
    for series in refs:
        visible = np.zeros(len(series), dtype=bool)
        for segment in (bottom, top):
            low, high = segment.get_ylim()
            visible |= (series >= low) & (series <= high)
        if not visible.all():
            raise ValueError(f"Reference values outside the displayed axes: {series[~visible]}")
    assert "Survey reference" in [label.get_text() for label in bottom.get_legend().get_texts()]
    scope["fig"].savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(scope["fig"])


if __name__ == "__main__":
    main()
