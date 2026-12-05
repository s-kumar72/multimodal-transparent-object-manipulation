"""
Per-scene comparison of finished policy runs on L0_vis (11 visibility cells, 120 test episodes each): success per
cell, the sensor weights per cell, and whether the weights follow which sensor sees the glass. Reads only the
episodes.json files that policy/eval.py writes, so it runs on a laptop without a GPU.

  python fusion/attention/helpers/compare_scenes.py --out DIR --run "Plain DP=RUN_DIR" --run "P9=RUN_DIR" ...

Writes to DIR:
  success_by_scene.png   which sensors show the glass in each cell (top) and success of every run per cell (below)
  weights_by_scene.png   mean weight of each sensor per cell, one block per run that logged weights (eval.py --save_w)
  summary.md             the same numbers as tables; weight AUC per sensor; each run against the first run with a
                         weight log (or --reference) on the same episodes, with the exact sign test

Weight AUC of a sensor: the probability that its mean weight in an episode of a cell where it shows the glass is above
that in an episode of a cell where it is blind (faint cells left out); 0.5 = no relation. The weights "follow" when the
AUC is 0.8 or more (the rule of round 3). Runs evaluated after round 4 also log the weights on the glass patches of the
predicted mask (w_glass); those are used when present, else the mean over the whole image (w).
"""
import argparse
import json
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

TEST_SETS = ("j_cells11", "k_cells11_heldout")
SENSORS = ("Color", "Depth", "Thermal")
COLORS = {"Color": "#7E7E86", "Depth": "#4A7FD3", "Thermal": "#C4573A"}
# 1 = shows the glass, 0.5 = faint, 0 = blind; cells as in policy/summarize_cells.py CELLS
SHOWS = {"Color":   [1, 0, 1, 1, 0, 0, 1, .5, 0, 0, .5],
         "Depth":   [1, 1, 0, 1, 0, 1, 0, 0, .5, 0, .5],
         "Thermal": [1, 1, 1, 0, 1, 0, 0, 0, 0, .5, .5]}
BG, INK, GRAY, NAVY = "#f5f5f5", "#3D3C4A", "#6B6A75", "#2E2A72"
FOLLOW_AUC = 0.8
fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": [f for f in ("Nunito", "DejaVu Sans") if f in fonts]})


def load(run_dir):
    eps = []
    for ts in TEST_SETS:
        f = Path(run_dir) / ts / "episodes.json"
        if f.exists():
            eps += [dict(e, _key=(ts, e["seed"])) for e in json.loads(f.read_text())]
    assert eps, f"no episodes.json under {run_dir} ({', '.join(TEST_SETS)})"
    return eps


def success_per_cell(eps):
    rates = [np.mean([e["outcome"] == "success" for e in eps if e["cell"] == c]) for c in range(11)]
    return rates, float(np.mean(rates))


def weights_per_episode(eps):
    """(n, 3) mean weight of each sensor over the steps of each episode and which log it is from (w_glass: on the glass
    patches; w: whole image), or (None, None) without a weight log."""
    for key in ("w_glass", "w"):
        if all(e.get(key) for e in eps):
            return np.array([np.mean(e[key], axis=0) for e in eps]), key
    return None, None


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


def weight_auc(eps, w):
    cells = np.array([e["cell"] for e in eps])
    out = {}
    for j, s in enumerate(SENSORS):
        shows = np.array([SHOWS[s][c] for c in cells])
        out[s] = auc(w[shows == 1, j], w[shows == 0, j])
    return out


def sign_test(a, b):
    """Paired comparison on the episodes both runs share: (n, only a succeeds, only b succeeds, two-sided p)."""
    ka = {e["_key"]: e["outcome"] == "success" for e in a}
    kb = {e["_key"]: e["outcome"] == "success" for e in b}
    both = sorted(set(ka) & set(kb))
    oa = sum(ka[k] and not kb[k] for k in both)
    ob = sum(kb[k] and not ka[k] for k in both)
    n = oa + ob
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(oa, ob) + 1)) / 2 ** n) if n else 1.0
    return len(both), oa, ob, p


def tile(ax, x, y, w, h, fc, ec="none", ls="-", lw=1.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=fc, ec=ec, ls=ls, lw=lw))


def sensor_grid(ax, x0, top, w):
    for c in range(11):
        ax.text(x0 + c * w + w / 2, top + 1.5, str(c), ha="center", fontsize=13, color=GRAY, weight="bold")
    ax.text(x0 - 2, top + 1.5, "who sees the glass", ha="right", fontsize=11.5, color=GRAY)
    for r, s in enumerate(SENSORS):
        y = top - 5.2 - r * 5.6
        ax.text(x0 - 2, y + 2.1, s, ha="right", va="center", fontsize=14, color=COLORS[s], weight="bold")
        for c, v in enumerate(SHOWS[s]):
            if v == 1:
                tile(ax, x0 + c * w + .4, y, w - 1.2, 4.2, COLORS[s])
            elif v == .5:
                tile(ax, x0 + c * w + .4, y, w - 1.2, 4.2, COLORS[s] + "40", COLORS[s], (0, (2, 2)))
            else:
                tile(ax, x0 + c * w + .4, y, w - 1.2, 4.2, "#ffffff", "#D3D1C7")
    return top - 5.2 - 2 * 5.6


def figure_success(runs, out):
    n = len(runs)
    H = 34 + 7.4 * n
    fig = plt.figure(figsize=(16, H / 10), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, H)
    ax.axis("off")
    x0, w = 40, 8.6
    ax.text(x0 + 11 * w + 5.2, H - 5 + 1.5, "avg", ha="center", fontsize=13, color=GRAY, weight="bold")
    y = sensor_grid(ax, x0, H - 5, w) - 6
    ax.text(x0 - 2, y, "grasp success", ha="right", fontsize=11.5, color=GRAY)
    cmap = plt.get_cmap("Purples")
    for name, r in runs.items():
        y -= 7.4
        ax.text(x0 - 2, y + 2.9, name, ha="right", va="center", fontsize=14, color=INK, weight="bold")
        for c, v in enumerate(r["cells"] + [r["avg"]]):
            xx = x0 + c * w if c < 11 else x0 + 11 * w + 1.2
            tile(ax, xx + .4, y, w - 1.2, 5.8, cmap(.12 + .8 * v), NAVY if c == 11 else "none", lw=1.6)
            ax.text(xx + (w - .4) / 2, y + 2.9, f"{v:.0%}", ha="center", va="center", fontsize=13,
                    color="white" if v > .5 else INK, weight="bold" if c == 11 else "normal")
    ax.text(x0 + 11 * w + 9.5, 2, "120 test episodes per scene type", ha="right", fontsize=10.5, color=GRAY)
    fig.savefig(out, dpi=200, facecolor=BG)
    plt.close(fig)


def figure_weights(runs, out):
    wr = {k: r for k, r in runs.items() if r["w_cell"] is not None}
    if not wr:
        return False
    H = 30 + 23 * len(wr)
    fig = plt.figure(figsize=(16, H / 10), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, H)
    ax.axis("off")
    x0, w = 40, 8.6
    ax.text(x0 + 11 * w + 5.2, H - 5 + 1.5, "AUC", ha="center", fontsize=13, color=GRAY, weight="bold")
    y = sensor_grid(ax, x0, H - 5, w) - 4
    for name, r in wr.items():
        y -= 4
        where = "on the glass" if r["wkey"] == "w_glass" else "whole image"
        ax.text(x0 - 2, y, f"{name}: sensor weights ({where})", ha="right", fontsize=12.5, color=INK, weight="bold")
        for j, s in enumerate(SENSORS):
            y -= 5.6
            ax.text(x0 - 2, y + 2.4, s, ha="right", va="center", fontsize=12.5, color=COLORS[s])
            for c in range(11):
                v = r["w_cell"][c][j]
                strength = min(1.0, max(0.0, (v - 1 / 3) / (1 / 3) * 0.5 + 0.5))   # 1/3 -> mid, 2/3 -> full
                tile(ax, x0 + c * w + .4, y, w - 1.2, 4.8, COLORS[s] + format(int(40 + 215 * strength), "02x"))
                ax.text(x0 + c * w + w / 2, y + 2.4, f"{v:.2f}", ha="center", va="center", fontsize=11,
                        color="white" if strength > .6 else INK)
            a = r["auc"][s]
            ax.text(x0 + 11 * w + 5.2, y + 2.4, "n/a" if np.isnan(a) else f"{a:.2f}", ha="center", va="center",
                    fontsize=12, color=NAVY if a >= FOLLOW_AUC else GRAY, weight="bold" if a >= FOLLOW_AUC else "normal")
        y -= 3
    ax.text(x0, 2, f"mean weight per episode, averaged per scene type; AUC ≥ {FOLLOW_AUC} (bold) = the weight follows "
            "whether the sensor sees the glass; equal weights = 0.33 everywhere", fontsize=10.5, color=GRAY)
    fig.savefig(out, dpi=200, facecolor=BG)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help='"LABEL=RUN_DIR", in the order of the rows')
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", help="LABEL every run is compared with (default: the first run with weights)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for spec in a.run:
        label, d = spec.split("=", 1)
        if not Path(d).exists():
            print(f"skipped {label}: no {d}")
            continue
        eps = load(d)
        cells, avg = success_per_cell(eps)
        w, wkey = weights_per_episode(eps)
        r = dict(dir=d, eps=eps, cells=cells, avg=avg, w_cell=None, auc=None, wkey=wkey)
        if w is not None:
            cl = np.array([e["cell"] for e in eps])
            r["w_cell"] = [w[cl == c].mean(0) for c in range(11)]
            r["auc"] = weight_auc(eps, w)
        runs[label] = r
    figure_success(runs, out / "success_by_scene.png")
    has_w = figure_weights(runs, out / "weights_by_scene.png")

    ref = a.reference or next((k for k, r in runs.items() if r["w_cell"] is not None), next(iter(runs)))
    L = ["# Per-scene comparison", "", "Written by `fusion/attention/helpers/compare_scenes.py`; figures in this folder.", "",
         "## Success per scene type", "", "| run | " + " | ".join(map(str, range(11))) + " | avg |",
         "|---|" + "---|" * 12]
    L += [f"| {k} | " + " | ".join(f"{v:.2f}" for v in r["cells"]) + f" | **{r['avg']:.3f}** |" for k, r in runs.items()]
    if has_w:
        L += ["", "## Sensor weights", "", f"Weight AUC (≥ {FOLLOW_AUC}: follows whether the sensor sees the glass).", "",
              "| run | Color | Depth | Thermal | weights follow | weights of |", "|---|---|---|---|---|---|"]
        for k, r in runs.items():
            if r["auc"]:
                fol = [s for s in SENSORS if r["auc"][s] >= FOLLOW_AUC]
                L.append(f"| {k} | " + " | ".join(f"{r['auc'][s]:.2f}" for s in SENSORS)
                         + f" | {', '.join(fol) if fol else 'none'} | "
                         + ("glass patches" if r["wkey"] == "w_glass" else "whole image") + " |")
    L += ["", f"## Against {ref}, same episodes", "",
          f"| run | avg | {ref} | only the run succeeds | only {ref} succeeds | sign test p |", "|---|---|---|---|---|---|"]
    for k, r in runs.items():
        if k == ref:
            continue
        n, oa, ob, p = sign_test(r["eps"], runs[ref]["eps"])
        L.append(f"| {k} | {r['avg']:.3f} | {runs[ref]['avg']:.3f} | {oa} | {ob} | {p:.2g} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out}/success_by_scene.png" + (f", {out}/weights_by_scene.png" if has_w else "") + f", {out}/summary.md")


if __name__ == "__main__":
    main()
