"""Shared plotting style and output helpers for all experiments."""

import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")                       # render to files, no window needed
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402

FIG_DIR = os.path.join(ROOT, "figures")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

# Colour-blind-checked categorical palette, used in this fixed order.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
           "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUES = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# One colour per method *family*; variants inside a family differ by line style.
FAMILY_COLOR = {"SD": PALETTE[0], "Newton": PALETTE[1],
                "CG": PALETTE[2], "QN": PALETTE[3]}
VARIANT_STYLE = ["-", "--", ":", "-."]
MARKERS = {"SD": "o", "Newton": "s", "CG": "^", "QN": "D"}


def family_of(name: str) -> str:
    if name.startswith("SD"):
        return "SD"
    if name.startswith("Newton"):
        return "Newton"
    if name.startswith("CG"):
        return "CG"
    return "QN"


_variant_seen = {}


def method_style(name: str) -> dict:
    """Stable colour (family) + line style (variant) for a method name."""
    fam = family_of(name)
    seen = _variant_seen.setdefault(fam, [])
    if name not in seen:
        seen.append(name)
    ls = VARIANT_STYLE[seen.index(name) % len(VARIANT_STYLE)]
    return {"color": FAMILY_COLOR[fam], "linestyle": ls}


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.labelcolor": INK2, "axes.edgecolor": "#b8b7b2",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "lines.linewidth": 2.0, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 9.5,
    })


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved figures/{name}")
    return path


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if v == 0 or (1e-3 <= abs(v) < 1e5):
            return f"{v:.4g}"
        return f"{v:.2e}"
    return str(v)


def write_table(name, headers, rows, title=None):
    """Write results/<name>.md (report-ready) and results/<name>.csv (raw)."""
    md = [f"### {title}\n" if title else "",
          "| " + " | ".join(headers) + " |",
          "|" + "|".join("---" for _ in headers) + "|"]
    md += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    text = "\n".join(line for line in md if line != "") + "\n"
    with open(os.path.join(RES_DIR, name + ".md"), "w") as fh:
        fh.write(text)
    with open(os.path.join(RES_DIR, name + ".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)
    print(text)
    return text


setup_style()
