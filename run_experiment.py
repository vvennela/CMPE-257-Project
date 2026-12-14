"""Run one reproducible CP experiment without modifying the legacy results.

The bootstrap information setting is explicit, all configuration is fingerprinted,
and incomplete/failed solutions are never scored as reconstructed datasets.
"""
import argparse
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import json
import math
import os
import pickle
import platform
import resource
import subprocess
import sys
import time
import traceback

from experiment_support import (
    ROOT, UPSTREAM, UPSTREAM_REVISION, ForestInformationView,
    atomic_json, file_hash, fingerprint, result_lock, verify_upstream,
)


def boolean(value):
    if value.lower() in ("1", "true", "yes"):
        return True
    if value.lower() in ("0", "false", "no"):
        return False
    raise argparse.ArgumentTypeError("Use 0/1 or false/true")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["compas", "adult", "default_credit"])
    parser.add_argument("--trees", type=int, required=True)
    parser.add_argument("--depth", default="None")
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument("--ccp-alpha", type=float, default=0.0)
    parser.add_argument("--bagging", type=boolean, required=True)
    parser.add_argument("--bootstrap-info", choices=["unknown", "known"], default="unknown")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train-size", type=int, default=100)
    parser.add_argument("--sample-size", type=int, default=1500)
    parser.add_argument("--n-random-sols", type=int, default=100)
    parser.add_argument("--run-tag", default="post-presentation")
    parser.add_argument("--upstream-dir", type=Path, default=UPSTREAM)
    parser.add_argument("--outdir", type=Path, default=ROOT / "runs")
    parser.add_argument("--resume", action="store_true", help="Skip a completed identical configuration; never overwrite it")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        args.depth = None if args.depth.lower() == "none" else int(args.depth)
    except ValueError:
        parser.error("depth must be None or a positive integer")
    for key in ("trees", "timeout", "threads", "train_size", "sample_size", "n_random_sols", "min_samples_leaf"):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    if args.depth is not None and args.depth <= 0:
        parser.error("depth must be positive")
    if not math.isfinite(args.ccp_alpha) or args.ccp_alpha < 0:
        parser.error("ccp-alpha must be finite and nonnegative")
    if args.sample_size <= args.train_size:
        parser.error("sample-size must exceed train-size, leaving a test set")
    if not args.bagging and args.bootstrap_info == "known":
        parser.error("known bootstrap counts only apply when bagging is enabled")
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocation and args.threads > int(allocation):
        parser.error("threads exceeds SLURM_CPUS_PER_TASK")
    return args


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def main(argv=None):
    args = parse_args(argv)
    upstream = verify_upstream(args.upstream_dir)
    sys.path.insert(0, str(upstream))
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from datasets_infos import datasets_ohe_vectors, predictions
    from utils import average_error, check_ohe, data_splitting, generate_random_sols
    from DRAFT import DRAFT

    dataset_path = upstream / "data" / f"{args.dataset}.csv"
    environment = {dist.metadata["Name"].lower(): dist.version for dist in metadata.distributions()}
    config = {
        "dataset": args.dataset, "trees": args.trees, "depth": args.depth,
        "min_samples_leaf": args.min_samples_leaf, "ccp_alpha": args.ccp_alpha,
        "bagging": args.bagging,
        "bootstrap_info": args.bootstrap_info if args.bagging else "not-applicable",
        "seed": args.seed, "timeout_s": args.timeout, "threads": args.threads,
        "train_size": args.train_size, "sample_size": args.sample_size,
        "n_random_sols": args.n_random_sols, "run_tag": args.run_tag,
        "method": "cp-sat", "upstream_revision": UPSTREAM_REVISION,
        "dataset_sha256": file_hash(dataset_path),
        "runner_sha256": file_hash(__file__),
        "controls_sha256": file_hash(ROOT / "experiment_support.py"),
        "python": platform.python_version(), "system": platform.system(),
        "dependencies": dict(sorted(environment.items())),
        "thread_environment": {key: os.environ.get(key) for key in
                               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
    }
    run_id = fingerprint(config)
    directory = args.outdir.resolve() / run_id
    result_path = directory / "result.json"
    if args.dry_run:
        print(json.dumps({"run_id": run_id, "result": str(result_path), "config": config}, indent=2))
        return 0

    with result_lock(directory):
        if result_path.exists():
            if not args.resume:
                raise FileExistsError(f"Result already exists: {result_path}; use --resume or a distinct --run-tag")
            previous = json.loads(result_path.read_text())
            if previous["config"] != config:
                raise RuntimeError("Stored configuration does not match its fingerprint")
            print(f"SKIP {run_id}: {previous['values']['solve_status']}")
            return 1 if previous["values"]["solve_status"] == "ERROR" else 0

        start = time.monotonic()
        payload = {"schema_version": 2, "run_id": run_id, "config": config, "values": {}, "meta": {
            "started_at_utc": utc_now(), "hostname": platform.node(),
            "machine": platform.machine(), "processor": platform.processor(),
            "os_release": platform.release(), "logical_cpus": os.cpu_count(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "project_revision": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
            "project_dirty": bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip()),
        }}
        atomic_json(directory / "config.json", config)
        # Preserve exact source even for a local exploratory run before a commit.
        (directory / "run_experiment.py").write_bytes(Path(__file__).read_bytes())
        (directory / "experiment_support.py").write_bytes((ROOT / "experiment_support.py").read_bytes())
        exit_code = 0
        try:
            np.random.seed(args.seed)
            df = pd.read_csv(dataset_path)
            if args.sample_size > len(df):
                raise ValueError(f"Requested {args.sample_size} rows but dataset has {len(df)}")
            df = df.sample(n=args.sample_size, random_state=args.seed, ignore_index=True)
            X_train, X_test, y_train, y_test = data_splitting(
                df, predictions[args.dataset], args.sample_size - args.train_size, args.seed)
            X_train = X_train.to_numpy()
            payload["meta"]["train_data_sha256"] = fingerprint({"X": X_train.tolist(), "y": y_train.tolist()})
            payload["meta"]["test_data_sha256"] = fingerprint({"X": X_test.to_numpy().tolist(), "y": y_test.tolist()})
            ohe = datasets_ohe_vectors[args.dataset]
            if not check_ohe(X_train, ohe) or not np.isin(X_train, [0, 1]).all():
                raise ValueError("This experiment runner requires the supplied binary/one-hot data")
            model = RandomForestClassifier(max_depth=args.depth, n_estimators=args.trees,
                                           min_samples_leaf=args.min_samples_leaf, ccp_alpha=args.ccp_alpha,
                                           bootstrap=args.bagging, random_state=args.seed, n_jobs=1)
            model.fit(X_train, y_train)
            # Retain the actual trained model and sampled data, as well as hashes.
            # Load pickle artifacts only from a trusted run produced by this project.
            (directory / "forest.pkl").write_bytes(pickle.dumps(model, protocol=5))
            np.savez_compressed(directory / "sampled_data.npz", X_train=X_train, y_train=y_train.to_numpy(),
                                X_test=X_test.to_numpy(), y_test=y_test.to_numpy(),
                                feature_names=np.asarray(X_test.columns, dtype=str))
            payload["meta"]["forest_file_sha256"] = file_hash(directory / "forest.pkl")
            payload["meta"]["sampled_data_file_sha256"] = file_hash(directory / "sampled_data.npz")
            payload["meta"]["forest_sha256"] = __import__("hashlib").sha256(pickle.dumps(
                [tree.tree_.__getstate__() for tree in model.estimators_], protocol=5)).hexdigest()
            payload["meta"]["feature_count"] = X_train.shape[1]
            payload["meta"]["test_size"] = len(X_test)
            values = payload["values"]
            values.update({"accuracy train": model.score(X_train, y_train),
                           "accuracy test": model.score(X_test.to_numpy(), y_test),
                           "rf_mean_leaves": float(np.mean([t.get_n_leaves() for t in model.estimators_])),
                           "rf_mean_depth": float(np.mean([t.get_depth() for t in model.estimators_])),
                           "rf_min_leaf_samples": int(min(t.tree_.n_node_samples[t.tree_.children_left == -1].min()
                                                          for t in model.estimators_))})
            view = ForestInformationView(model, args.bootstrap_info)
            attack_start = time.monotonic()
            result = DRAFT(view, ohe).fit(bagging=args.bagging, method="cp-sat",
                                         timeout=args.timeout, n_jobs=args.threads,
                                         seed=args.seed, verbosity=False)
            payload["meta"].update({"attack_wall_time_s": time.monotonic() - attack_start,
                                    "bootstrap_metadata_requests": view.bootstrap_requests,
                                    "bootstrap_metadata_disclosures": view.bootstrap_disclosures})
            if args.bagging and (view.bootstrap_requests == 0 or
                                (args.bootstrap_info == "known" and view.bootstrap_disclosures == 0)):
                raise RuntimeError("DRAFT did not exercise the requested bootstrap information path")
            status = result["status"]
            values.update({"solve_status": status, "solve_duration_time": result["duration"],
                           "real_max_depth": result["max_max_depth"], "mean-error": None})
            if status in ("OPTIMAL", "FEASIBLE"):
                reconstructed = np.asarray(result["reconstructed_data"])
                if reconstructed.shape != X_train.shape or not np.isin(reconstructed, [0, 1]).all() or not check_ohe(reconstructed, ohe):
                    raise RuntimeError("Invalid reconstruction shape, binary values, or one-hot groups")
                error, matching = average_error(reconstructed, X_train)
                values["mean-error"] = error
                np.savez_compressed(directory / "reconstruction.npz", reconstructed=reconstructed,
                                    matched_original_indices=matching)
                payload["meta"]["reconstruction_file_sha256"] = file_hash(directory / "reconstruction.npz")
            elif status != "UNKNOWN":
                raise RuntimeError(f"Unexpected solver outcome: {status}")
            # A failed run has no reconstruction error. Its random baseline stays a separate metric.
            guesses = generate_random_sols(len(X_train), X_train.shape[1], dataset_ohe_groups=ohe,
                                           n_sols=args.n_random_sols, seed=args.seed)
            values["random_error"] = sum(average_error(guess, X_train)[0] for guess in guesses) / len(guesses)
        except Exception as exc:
            exit_code = 1
            payload["values"]["solve_status"] = "ERROR"
            payload["values"]["mean-error"] = None
            payload["meta"]["exception"] = f"{type(exc).__name__}: {exc}"
            (directory / "error.txt").write_text(traceback.format_exc())
        payload["meta"].update({"completed_at_utc": utc_now(), "total_wall_time_s": time.monotonic() - start,
                                "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                                (1024 ** 2 if platform.system() == "Darwin" else 1024)})
        atomic_json(result_path, payload)
        print(f"{payload['values']['solve_status']} {args.dataset} trees={args.trees} "
              f"bagging={args.bagging} info={config['bootstrap_info']} error={payload['values'].get('mean-error')} -> {result_path}")
        if exit_code:
            print(payload["meta"]["exception"], file=sys.stderr)
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
