"""
compare_local.py -- compare your results_mine/*.json with the authors' shipped results.

Run from the project root:
    python compare_local.py
    python compare_local.py --mine results_mine --ship results/results_cp-sat

Prints, for every (dataset, bagging, trees) you have run:
  - how many seeds you have and how many have a shipped counterpart
  - mean reconstruction error, yours vs shipped (same seeds only)
  - the per-seed errors, so large gaps are visible
  - checks that should match EXACTLY: random baseline, train/test accuracy
  - solver statuses
"""
import argparse, glob, json, os, re
import pandas as pd

PAT = re.compile(r"(.+)_(\d+)_(None|\d+)_(\d+)_bagging-(True|False)_cp-sat\.json")

def load(folder):
    rows = {}
    for f in glob.glob(os.path.join(folder, "*.json")):
        m = PAT.match(os.path.basename(f))
        if not m:
            continue
        ds, t, d, s, b = m.groups()
        v = json.load(open(f))["values"]
        rows[(ds, int(t), d, int(s), b)] = v
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", default="results_mine")
    ap.add_argument("--ship", default=os.path.join("results", "results_cp-sat"))
    a = ap.parse_args()

    mine, ship = load(a.mine), load(a.ship)
    print(f"mine: {len(mine)} files in {a.mine} | shipped: {len(ship)} files in {a.ship}\n")
    if not mine:
        print("No result files found. Run from the project root, after running run_cell.py.")
        return

    cells = sorted({(k[0], k[4], k[1], k[2]) for k in mine})
    for ds, b, t, d in cells:
        seeds = sorted(k[3] for k in mine if (k[0], k[4], k[1], k[2]) == (ds, b, t, d))
        have = [s for s in seeds if (ds, t, d, s, b) in ship]
        print(f"== {ds} | bagging={b} | trees={t} | depth={d} | seeds run: {seeds}")
        if not have:
            print("   no shipped counterpart for these seeds\n"); continue
        e_me = [mine[(ds, t, d, s, b)]["mean-error"] for s in have]
        e_sh = [ship[(ds, t, d, s, b)]["mean-error"] for s in have]
        print(f"   mean error  mine {sum(e_me)/len(e_me):.4f} | shipped {sum(e_sh)/len(e_sh):.4f}   (same {len(have)} seeds)")
        for s, x, y in zip(have, e_me, e_sh):
            mv, sv = mine[(ds, t, d, s, b)], ship[(ds, t, d, s, b)]
            rnd_ok = abs(mv["random_error"] - sv["random_error"]) < 1e-9
            acc_ok = abs(mv["accuracy test"] - sv["accuracy test"]) < 1e-9 and \
                     abs(mv["accuracy train"] - sv["accuracy train"]) < 1e-9
            print(f"   seed {s}: err {x:.4f} vs {y:.4f} (diff {x-y:+.4f}) | status {mv['solve_status']} vs {sv['solve_status']}"
                  f" | solve {mv['solve_duration_time']:.0f}s vs {sv['solve_duration_time']:.0f}s"
                  f" | random-baseline match: {'yes' if rnd_ok else 'NO'} | accuracy match: {'yes' if acc_ok else 'NO'}")
        print()

if __name__ == "__main__":
    main()
