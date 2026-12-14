"""Experiment controls around the unchanged, pinned upstream DRAFT implementation."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import os
import subprocess
import tempfile
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
UPSTREAM_REVISION = "22e832e3726a9f18bbbeaed108a220ef4db237fb"
UPSTREAM = ROOT / ".vendor" / "DRAFT"


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def verify_upstream(path):
    path = Path(path).resolve()
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if revision != UPSTREAM_REVISION or dirty:
        raise ValueError("Use the clean pinned DRAFT checkout created by scripts/setup.sh")
    return path


class ForestInformationView(RandomForestClassifier):
    """Expose the same trained forest while explicitly controlling bootstrap metadata.

    Subclassing satisfies DRAFT's RandomForestClassifier type check. The trained
    model is forwarded unchanged; this view is only used for reconstruction.
    Unknown-count mode hides only estimators_samples_: DRAFT then uses its existing
    inference/MLE path. It does not change trees, counts at leaves, or labels.
    """
    def __init__(self, forest, bootstrap_info):
        if bootstrap_info not in ("known", "unknown"):
            raise ValueError("bootstrap_info must be known or unknown")
        self._forest = forest
        self.bootstrap_info = bootstrap_info
        self.bootstrap_requests = 0
        self.bootstrap_disclosures = 0

    @property
    def estimators_samples_(self):
        self.bootstrap_requests += 1
        if self.bootstrap_info == "unknown":
            raise AttributeError("Bootstrap counts withheld by the experimental protocol")
        samples = self._forest.estimators_samples_
        self.bootstrap_disclosures += 1
        return samples

    def __getattr__(self, name):
        # Do not forward a failed property lookup to the underlying forest.
        if name == "estimators_samples_":
            raise AttributeError("Bootstrap counts withheld by the experimental protocol")
        return getattr(self._forest, name)


@contextmanager
def result_lock(directory):
    """POSIX advisory lock; automatically released if a worker is killed."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"An experiment is already writing {directory}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, suffix=".tmp") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)
