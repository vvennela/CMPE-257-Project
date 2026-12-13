"""
make_charts.py -- draw report charts from results_mine/ and the authors' shipped results.

Run from the project root:
    python make_charts.py
    python make_charts.py --mine results_mine --ship results/results_cp-sat --bag-dataset compas --bag-trees 10 --ours-label "Ours (sklearn 1.9.1)"

Writes PNG files to figures_mine/ (not the repo's own figures/ folder):
  fig1_error_vs_trees.png    no-bagging reconstruction error vs number of trees, per dataset
  fig2_bagging_effect.png    bagging vs no bagging for one cell, per-seed dots + mean

Runs with solve_status UNKNOWN are scored as the random baseline by the attack script (no
solution was found), so by default they are EXCLUDED from the means and counted in the labels.
Use --keep-unknown to include them as the script scored them.
"""
import argparse, glob, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAT = re.compile(r"(.+)_(\d+)_(None|\d+)_(\d+)_bagging-(True|False)_cp-sat\.json")
BLUE, ORANGE, GREY, GREEN = "#0072B2", "#D55E00", "#777777", "#009E73"   # colour-blind safe

def load(folder):
    out = []
    for f in glob.glob(os.path.join(folder, "*.json")):
        m = PAT.match(os.path.basename(f))
        if not m:
            continue
        ds, t, d, s, b = m.groups()
        v = json.load(open(f))["values"]
        out.append(dict(ds=ds, trees=int(t), depth=d, seed=int(s), bag=(b == "True"),
                        err=v["mean-error"], rnd=v["random_error"], status=v["solve_status"]))
    return out

def select(rows, ds, bag, depth="None", keep_unknown=False):
    r = [x for x in rows if x["ds"] == ds and x["bag"] == bag and x["depth"] == depth]
    n_unknown = {}
    for x in r:
        if x["status"] == "UNKNOWN":
            n_unknown[x["trees"]] = n_unknown.get(x["trees"], 0) + 1
    if not keep_unknown:
        r = [x for x in r if x["status"] != "UNKNOWN"]
    return r, n_unknown

def curve(rows):
    trees = sorted({x["trees"] for x in rows})
    mean = [np.mean([x["err"] for x in rows if x["trees"] == t]) for t in trees]
    std = [np.std([x["err"] for x in rows if x["trees"] == t], ddof=1)
           if sum(1 for x in rows if x["trees"] == t) > 1 else 0 for t in trees]
    return trees, np.array(mean), np.array(std)

def fig1(mine, ship, out, keep_unknown, ours="Ours"):
    datasets = [d for d in ("adult", "compas", "default_credit") if any(x["ds"] == d for x in mine)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.2), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for rows, lab, col, mk, ls in ((ship, "Shipped (authors)", BLUE, "o", "-"),
                                       (mine, ours, ORANGE, "s", "--")):
            r, unk = select(rows, ds, False, keep_unknown=keep_unknown)
            if rows is ship:   # only plot shipped trees that we also ran, so the curves are comparable
                have = {x["trees"] for x in mine if x["ds"] == ds and not x["bag"]}
                r = [x for x in r if x["trees"] in have]
            if not r:
                continue
            t, m, s = curve(r)
            ax.errorbar(t, m, yerr=s, label=lab, color=col, marker=mk, linestyle=ls,
                        capsize=3, linewidth=1.8, markersize=6)
            if rows is mine and unk and not keep_unknown:
                ax.annotate("UNKNOWN runs excluded: " + ", ".join(f"{k} trees: {v}" for k, v in sorted(unk.items())),
                            xy=(0.02, 0.03), xycoords="axes fraction", fontsize=7.5, color=GREY)
        rnd = np.mean([x["rnd"] for x in mine if x["ds"] == ds])
        ax.axhline(rnd, color=GREY, linestyle=":", label="Random guessing")
        ax.set_xscale("log"); ax.set_xlabel("Trees in the forest (log scale)")
        ticks = sorted({x["trees"] for x in mine if x["ds"] == ds and not x["bag"]})
        ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
        ax.set_ylabel("Reconstruction error (lower = attack better)")
        ax.set_title(f"{ds} (no bagging)"); ax.grid(alpha=0.3)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    fig.suptitle("Reconstruction error vs forest size (mean ± std over seeds)", y=1.02)
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)

def fig2(mine, ship, ds, trees, out, keep_unknown, ours="Ours"):
    groups = [("Shipped\nno bagging", ship, False, BLUE, "o"), (ours + "\nno bagging", mine, False, ORANGE, "s"),
              ("Shipped\nbagging", ship, True, BLUE, "o"), (ours + "\nbagging", mine, True, ORANGE, "s")]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    rng = np.random.default_rng(0)
    labels, used, tops = [], 0, []
    for i, (lab, rows, bag, col, mk) in enumerate(groups):
        r, unk = select(rows, ds, bag, keep_unknown=keep_unknown)
        r = [x for x in r if x["trees"] == trees]
        n_unk = unk.get(trees, 0)
        labels.append(lab + (f"\n(n={len(r)}" + (f", {n_unk} unknown excl." if n_unk and not keep_unknown else "") + ")"))
        if not r:
            continue
        used += 1
        vals = [x["err"] for x in r]
        ax.bar(i, np.mean(vals), color=col, alpha=0.35, width=0.6)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, color=col, marker=mk, s=38, zorder=3,
                   edgecolor="black", linewidth=0.5)
        tops.append(max(vals))
        ax.text(i, max(vals) * 1.04 + 0.0015, f"mean {np.mean(vals):.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    rnd = [x["rnd"] for x in mine if x["ds"] == ds and x["trees"] == trees]
    if tops:
        ax.set_ylim(0, max(tops) * 1.3 + 0.004)
    if rnd:   # drawn as a note: the line itself would be far above the data and flatten the comparison
        ax.text(0.99, 0.97, f"Random guessing = {np.mean(rnd):.3f} (off scale)", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=GREY)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Reconstruction error (lower = attack better)")
    ax.set_title(f"{ds}, {trees} trees: effect of bagging\n(dots = individual seeds, bars = mean)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    return used

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", default="results_mine")
    ap.add_argument("--ship", default=os.path.join("results", "results_cp-sat"))
    ap.add_argument("--outdir", default="figures_mine")
    ap.add_argument("--bag-dataset", default="compas")
    ap.add_argument("--bag-trees", type=int, default=10)
    ap.add_argument("--keep-unknown", action="store_true")
    ap.add_argument("--ours-label", default="Ours", help='e.g. "Ours (sklearn 1.9.1)"')
    a = ap.parse_args()
    mine, ship = load(a.mine), load(a.ship)
    print(f"loaded {len(mine)} of your files, {len(ship)} shipped files")
    if not mine:
        raise SystemExit("no result files in " + a.mine)
    os.makedirs(a.outdir, exist_ok=True)
    p1 = os.path.join(a.outdir, "fig1_error_vs_trees.png"); fig1(mine, ship, p1, a.keep_unknown, a.ours_label); print("wrote", p1)
    if any(x["bag"] for x in mine):
        p2 = os.path.join(a.outdir, "fig2_bagging_effect.png")
        fig2(mine, ship, a.bag_dataset, a.bag_trees, p2, a.keep_unknown, a.ours_label); print("wrote", p2)
    else:
        print("no bagging runs in your folder, skipping fig2")

if __name__ == "__main__":
    main()
