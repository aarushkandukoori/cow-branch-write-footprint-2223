"""Entry point. A toy illustration on synthetic data.

Inspired by Hartman et al., "Introducing Branched-Database TDD: Copy-on-Write
Branching as the Missing Economics of Test-Driven Development on Real Data"
(arXiv:2612.12223).

Question the toy asks: once creating a branch is cheap, what sets the copy cost
of one test cycle on it? Here a branch copies a page on first write, so the
cost is the number of distinct pages the cycle writes. We sweep table size,
writes per cycle and write layout, and compare counts to closed-form
expectations. All sizes, patterns and counts are the toy's own choices.

The simulation uses only the Python standard library. The figure is drawn with
matplotlib when it is installed, otherwise with the built-in stdlib PNG writer
in png_plot.py. results.json does not depend on which renderer is used.

Run from the repo root:  python3 src/run_demo.py
"""
import json
import os
import random
import time

import png_plot
from cow_store import (
    N_COLS, ROWS_PER_PAGE, Branch, ParentTable, expected_pages_clustered,
    expected_pages_uniform, make_skew_sampler, pick_rows,
)

SEED = 7
SIZES = [16_384, 131_072, 1_048_576]            # rows (256, 2048, 16384 pages)
WRITES = [1, 3, 10, 30, 100, 300, 1000, 3000]   # row writes per test cycle
PATTERNS = ["clustered", "skewed", "uniform"]
CYCLES = 100                                    # simulated cycles per setting
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")
SUPTITLE = "Toy CoW branch: pages copied per test cycle (synthetic data)"


def run_grid(rng):
    """Run every (size, pattern, writes) setting and return mean pages copied."""
    measured = {}
    checks = {"parent_unchanged": 1, "readback_failures": 0}
    for n_rows in SIZES:
        parent = ParentTable(n_rows, rng)
        before = parent.digest()
        skew = make_skew_sampler(n_rows, rng)
        for pattern in PATTERNS:
            for w in WRITES:
                total = 0
                for c in range(CYCLES):
                    branch = Branch(parent)          # cheap: no pages copied
                    rows = pick_rows(pattern, n_rows, w, rng, skew)
                    cols = [rng.randrange(N_COLS) for _ in range(w)]
                    marker = -(c + 1)                # never present in parent
                    write = branch.write
                    for r, col in zip(rows, cols):
                        write(r, col, marker)
                    # Branch sees its own write, parent does not.
                    if branch.read(rows[-1], cols[-1]) != marker:
                        checks["readback_failures"] += 1
                    if parent.value(rows[-1], cols[-1]) == marker:
                        checks["readback_failures"] += 1
                    total += branch.pages_copied
                    branch.discard()
                measured[(pattern, n_rows, w)] = total / CYCLES
        if parent.digest() != before:
            checks["parent_unchanged"] = 0
        del parent, skew
    return measured, checks


def max_rel_error(measured):
    """Largest relative gap between simulation and formula (uniform, clustered)."""
    worst = 0.0
    for n_rows in SIZES:
        n_pages = n_rows // ROWS_PER_PAGE
        for w in WRITES:
            pairs = [
                (measured[("uniform", n_rows, w)], expected_pages_uniform(n_pages, w)),
                (measured[("clustered", n_rows, w)], expected_pages_clustered(w)),
            ]
            for got, want in pairs:
                worst = max(worst, abs(got - want) / want)
    return worst


def figure_panels(measured):
    """Renderer-neutral description of the two figure panels."""
    xlabel = "row writes per test cycle"
    left = {"title": "Uniform writes, 3 table sizes", "xlabel": xlabel,
            "ylabel": "pages copied by the branch (mean)", "series": [], "hlines": []}
    for n_rows, mk, g in zip(SIZES, ["o", "s", "^"], [0.0, 0.35, 0.6]):
        n_pages = n_rows // ROWS_PER_PAGE
        left["series"].append({
            "x": WRITES, "y": [measured[("uniform", n_rows, w)] for w in WRITES],
            "marker": mk, "line": "none", "gray": g, "label": f"{n_pages} pages"})
        left["series"].append({
            "x": WRITES, "y": [expected_pages_uniform(n_pages, w) for w in WRITES],
            "marker": None, "line": "dotted", "gray": g, "label": None})
        left["hlines"].append((n_pages, g))

    big = SIZES[-1]
    big_pages = big // ROWS_PER_PAGE
    right = {"title": f"Write layout, {big_pages} pages", "xlabel": xlabel,
             "ylabel": "", "series": [], "hlines": []}
    styles = {"clustered": ("s", 0.0), "skewed": ("D", 0.45), "uniform": ("^", 0.7)}
    for pattern in PATTERNS:
        mk, g = styles[pattern]
        right["series"].append({
            "x": WRITES, "y": [measured[(pattern, big, w)] for w in WRITES],
            "marker": mk, "line": "solid", "gray": g, "label": pattern})
    right["series"].append({
        "x": WRITES, "y": [expected_pages_clustered(w) for w in WRITES],
        "marker": None, "line": "dotted", "gray": 0.0, "label": "formulas (dotted)"})
    right["series"].append({
        "x": WRITES, "y": [expected_pages_uniform(big_pages, w) for w in WRITES],
        "marker": None, "line": "dotted", "gray": 0.7, "label": None})
    return [left, right]


def save_figure(panels, path):
    """Use matplotlib if available, else the stdlib PNG writer. Returns renderer name."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        png_plot.render(panels, SUPTITLE, path)
        return "built-in stdlib PNG writer (matplotlib not installed)"

    fig, axes = plt.subplots(1, len(panels), figsize=(7.5, 4.6), dpi=120)
    ls_map = {"none": "none", "solid": "-", "dotted": ":"}
    for ax, p in zip(axes, panels):
        for s in p["series"]:
            ax.plot(s["x"], s["y"], marker=s["marker"] or "", color=str(s["gray"]),
                    linestyle=ls_map[s["line"]],
                    linewidth=0.8 if s["line"] == "solid" else 1,
                    label=s["label"])
        for y, g in p["hlines"]:
            ax.axhline(y, color=str(g), linestyle="--", linewidth=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(p["xlabel"])
        if p["ylabel"]:
            ax.set_ylabel(p["ylabel"])
        ax.set_title(p["title"], fontsize=9)
        if any(s["label"] for s in p["series"]):
            ax.legend(fontsize=7)
    fig.suptitle(SUPTITLE, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return "matplotlib"


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    measured, checks = run_grid(rng)

    small, large = SIZES[0], SIZES[-1]
    p_small, p_large = small // ROWS_PER_PAGE, large // ROWS_PER_PAGE
    results = {
        "pages_small": p_small,
        "pages_large": p_large,
        "uniform_w300_small": round(measured[("uniform", small, 300)], 2),
        "uniform_w300_large": round(measured[("uniform", large, 300)], 2),
        "clustered_w300_small": round(measured[("clustered", small, 300)], 2),
        "clustered_w300_large": round(measured[("clustered", large, 300)], 2),
        "skewed_w300_large": round(measured[("skewed", large, 300)], 2),
        "uniform_w3000_small_frac": round(measured[("uniform", small, 3000)] / p_small, 4),
        "uniform_w3000_large_frac": round(measured[("uniform", large, 3000)] / p_large, 4),
        "max_rel_err_vs_formula": round(max_rel_error(measured), 4),
        "parent_unchanged": checks["parent_unchanged"],
        "readback_failures": checks["readback_failures"],
    }
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    renderer = save_figure(figure_panels(measured), os.path.join(OUT, "figure.png"))

    print("Toy copy-on-write branch demo (synthetic data, seed %d)" % SEED)
    print("Branch creation copies 0 pages by construction. Copy cost per cycle:")
    for k, v in results.items():
        print(f"  {k:26s} {v}")
    print("Figure renderer: " + renderer)
    print("Done in %.1f s. Wrote results/results.json and results/figure.png"
          % (time.time() - t0))


if __name__ == "__main__":
    main()
