"""
run_cell.py -- run ONE reconstruction experiment (one "cell" of the paper's grid).

This mirrors data_extraction_from_rf_experiments.py for method="cp-sat", with the
grid / --expe_id / local_tests machinery removed and the parameters taken from the
command line instead. Same sampling, same split, same model, same evaluation,
same JSON schema and file name, so outputs can be compared directly with
results/results_cp-sat/*.json shipped in the repo.

Differences from the original (all intentional):
  * train_size defaults to 100 (the original script has 10, but the shipped
    results were produced with 100 training / 1400 test examples).
  * results go to --outdir (default results_mine/), never into the shipped folders.
  * extra metadata (library versions, timeout, threads) is stored in the JSON.

Example:
    python run_cell.py --dataset compas --trees 10 --depth None --bagging 0 --seed 0
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from datasets_infos import datasets_ohe_vectors, predictions
from utils import data_splitting, average_error, generate_random_sols, check_ohe


def str2bool(s):
    return str(s).lower() in ("1", "true", "t", "yes")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["compas", "adult", "default_credit"])
    p.add_argument("--trees", type=int, required=True)
    p.add_argument("--depth", default="None", help="int or None")
    p.add_argument("--bagging", type=str2bool, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=int, default=1800, help="solver time limit in seconds (paper: 18000)")
    p.add_argument("--threads", type=int, default=0, help="solver threads (0 = all available)")
    p.add_argument("--train-size", type=int, default=100)
    p.add_argument("--sample-size", type=int, default=1500)
    p.add_argument("--n-random-sols", type=int, default=100)
    p.add_argument("--outdir", default="results_mine")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()

    max_depth = None if a.depth in ("None", "none") else int(a.depth)
    n_threads = a.threads if a.threads > 0 else -1  # DRAFT.fit: -1 = all threads
    os.makedirs(a.outdir, exist_ok=True)

    filename = f"{a.dataset}_{a.trees}_{max_depth}_{a.seed}_bagging-{a.bagging}_cp-sat"
    out_path = os.path.join(a.outdir, filename + ".json")

    np.random.seed(a.seed)

    # ---- data: identical to the original script -------------------------------------
    ohe_vector = datasets_ohe_vectors[a.dataset]
    df = pd.read_csv(f"data/{a.dataset}.csv")
    df = df.sample(n=a.sample_size, random_state=a.seed, ignore_index=True)
    X_train, X_test, y_train, y_test = data_splitting(
        df, predictions[a.dataset], a.sample_size - a.train_size, a.seed)
    X_train = X_train.to_numpy()
    assert X_train.shape[0] == a.train_size, X_train.shape
    assert check_ohe(X_train, ohe_vector), "one-hot encoding check failed"

    # ---- target model ---------------------------------------------------------------
    clf = RandomForestClassifier(max_depth=max_depth, n_estimators=a.trees,
                                 bootstrap=a.bagging, random_state=a.seed)
    clf = clf.fit(X_train, y_train)
    acc_train = clf.score(X_train, y_train)
    acc_test = clf.score(X_test, y_test)

    # ---- attack ---------------------------------------------------------------------
    from DRAFT import DRAFT
    extractor = DRAFT(clf, ohe_vector)
    t0 = time.time()
    res = extractor.fit(bagging=a.bagging, method="cp-sat", timeout=a.timeout,
                        verbosity=a.verbose, n_jobs=n_threads, seed=a.seed)
    wall = time.time() - t0

    status = res["status"]
    x_sol = res["reconstructed_data"]

    # ---- evaluation: identical to the original script --------------------------------
    x_train_list = X_train.tolist()
    e_mean, _ = average_error(x_sol, x_train_list)

    rand_err = 0
    rand_sols = generate_random_sols(len(x_train_list), X_test.shape[1],
                                     dataset_ohe_groups=ohe_vector,
                                     n_sols=a.n_random_sols, seed=a.seed)
    for e in rand_sols:
        rand_err += average_error(e, x_train_list)[0]
    rand_err /= len(rand_sols)

    # The original script scores runs with no usable solution as the random baseline.
    scored_as_random = status == "UNKNOWN"
    if scored_as_random:
        e_mean = rand_err

    out = {"values": {
        "n_trees": a.trees,
        "max_depth": max_depth,
        "real_max_depth": res["max_max_depth"],
        "seed": a.seed,
        "accuracy test": acc_test,
        "accuracy train": acc_train,
        "solve_status": status,
        "mean-error": e_mean,
        "random_error": rand_err,
        "solve_duration_time": res["duration"],
    }, "meta": {
        "dataset": a.dataset,
        "bagging": a.bagging,
        "train_size": a.train_size,
        "timeout_s": a.timeout,
        "threads": a.threads,
        "wall_time_s": wall,
        "scored_as_random_baseline": scored_as_random,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "ortools": __import__("ortools").__version__,
    }}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=4)

    print(f"{filename}: status={status} error={e_mean:.4f} (random={rand_err:.4f}) "
          f"solve={res['duration']:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
