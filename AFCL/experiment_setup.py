"""
Shared data and trial setup for reproducing the AFCL experiments.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans, kmeans_plusplus


PUBLIC_DATA_DIR = (
    Path(__file__).resolve().parent / "AFCL-master" / "AFCL_source_code_AAAI" / "public_data"
)

# The last value is the reference k* in Table 2, which can differ from the
# number of distinct labels in the bundled CSV.
_PUBLIC_DATA = {
    "SE": ("seeds.csv", 3),
    "IR": ("iris.csv", 3),
    "AL": ("avila_train.csv", 12),
    "AB": ("abalone.csv", 29),
    "CC": ("Cancer.csv", 2),
    "AC": ("accent-mfcc-data-1.csv", 6),
    "SG": ("segement.csv", 7),
    "LI": ("Live_20210128.csv", 2),
    "PA": ("parkinson.csv", 2),
    "AU": ("audit_risk.csv", 2),
    "TF": ("trans.csv", 2),
}

BENCHMARK_DATASETS = ("SD1", "SD2", *_PUBLIC_DATA)
CONVERGENCE_DATASETS = ("SD1", "IR", "SE", "AL")
PERFORMANCE_TRIALS = 20
EFFICIENCY_SAMPLE_SIZES = (40_000, 80_000, 120_000, 160_000, 200_000)
EFFICIENCY_FEATURE_COUNTS = (500, 1_000, 1_500, 2_000, 2_500)

_SD1_MEANS = ((1, 1), (1, 5), (5, 5), (5, 1))
_MISSING_VALUES = {"", "?", "na", "nan", "n/a", "null"}


@dataclass(frozen=True)
class Dataset:
    name: str
    X: NDArray[np.float64]
    y_true: NDArray[np.int64]
    class_names: tuple[str, ...]
    paper_k: int


@dataclass(frozen=True)
class ExperimentSetup:
    dataset: Dataset
    client_ids: NDArray[np.int64]
    clients: tuple[NDArray[np.float64], ...]
    initial_seeds: NDArray[np.float64]
    participation_probabilities: NDArray[np.float64]
    rounds: int
    schedule_seed: int
    eta: float = 1e-3
    xi: float = 1.0

    def iter_rounds(self) -> Iterator[tuple[tuple[int, NDArray[np.float64]], ...]]:
        """Replay the same participating IDs and shuffled local rows on each call."""
        rng = np.random.default_rng(self.schedule_seed)
        for _ in range(self.rounds):
            active = np.flatnonzero(rng.random(len(self.clients)) < self.participation_probabilities)
            yield tuple((int(g), rng.permutation(self.clients[g])) for g in active)


def _minmax(raw: NDArray[np.float64]) -> NDArray[np.float64]:
    """Scale all clients in a shared coordinate system, as in the MATLAB setup."""
    low = raw.min(axis=0)
    span = raw.max(axis=0) - low
    X = np.ones_like(raw, dtype=np.float64)
    np.divide(raw - low, span, out=X, where=span != 0)
    return X


def _synthetic_data(name: str, raw: NDArray[np.float64], sizes: Sequence[int]) -> Dataset:
    k = len(sizes)
    return Dataset(name, _minmax(raw), np.repeat(np.arange(k), sizes), tuple(map(str, range(k))), k)


def _sample_sd1(seed: int) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    rng = np.random.default_rng(seed)
    sizes = (1_500, 500, 200, 100)
    cov = 0.1 * np.eye(2)
    raw = np.vstack([rng.multivariate_normal(mean, cov, n) for mean, n in zip(_SD1_MEANS, sizes)])
    return raw, sizes


def _sample_sd2(seed: int) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    rng = np.random.default_rng(seed)
    means = ((10, 1), (1, 10), (1, 1), (9, 11), (11, 10))
    sizes = (500, 1_000, 1_000, 200, 200)
    covariances = (
        0.9 * np.eye(2),
        np.array([[1.0, -0.7], [-0.7, 1.0]]),
        np.array([[1.0, 0.3], [0.3, 1.0]]),
        0.3 * np.eye(2),
        0.3 * np.eye(2),
    )
    raw = np.vstack([
        rng.multivariate_normal(mean, cov, n) for mean, cov, n in zip(means, covariances, sizes)
    ])
    return raw, sizes


def load_dataset(name: str, *, seed: int = 11, data_dir: str | Path = PUBLIC_DATA_DIR) -> Dataset:
    """Load one of the 13 datasets using its Table 2 abbreviation."""
    name = name.strip().upper()
    if name == "SD1":
        return _synthetic_data(name, *_sample_sd1(seed))
    if name == "SD2":
        return _synthetic_data(name, *_sample_sd2(seed))
    if name not in _PUBLIC_DATA:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {', '.join(BENCHMARK_DATASETS)}.")

    filename, paper_k = _PUBLIC_DATA[name]
    path = Path(data_dir) / filename
    features = []
    labels = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle)
        header = next(rows)
        first_feature = 1 if name == "CC" else 0
        for line, row in enumerate(rows, start=2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path.name} row {line} has {len(row)} columns, expected {len(header)}.")
            fields = [value.strip() for value in row[first_feature:]]
            if any(value.lower() in _MISSING_VALUES for value in fields):
                continue
            point = [float(value) for value in fields[:-1]]
            if np.isfinite(point).all():
                features.append(point)
                labels.append(fields[-1])

    if not features:
        raise ValueError(f"No complete rows in {path}.")
    class_names, y_true = np.unique(labels, return_inverse=True)
    return Dataset(name, _minmax(np.asarray(features)), y_true, tuple(class_names.tolist()), paper_k)


def make_efficiency_dataset(n_samples: int, n_features: int, *, seed: int = 11) -> Dataset:
    """Generate a four-cluster dataset for an appendix efficiency sweep.

    The 2-D case follows the fixed centers and variance in the MATLAB backup.
    The high-dimensional case follows its random-center, unit-variance setup.
    """
    if n_samples < 4 or n_features < 2:
        raise ValueError("Use at least four samples and two features.")
    rng = np.random.default_rng(seed)
    per_cluster, extra = divmod(n_samples, 4)
    sizes = tuple(per_cluster + (i < extra) for i in range(4))
    means = np.asarray(_SD1_MEANS) if n_features == 2 else rng.uniform(0, 10, size=(4, n_features))
    scale = np.sqrt(0.1) if n_features == 2 else 1.0
    raw = np.vstack([rng.normal(mean, scale, size=(n, n_features)) for mean, n in zip(means, sizes)])
    return _synthetic_data(f"Efficiency-{n_samples}x{n_features}", raw, sizes)


def _assemble_setup(
    dataset: Dataset,
    client_ids: NDArray[np.int64],
    probabilities: Sequence[float],
    *,
    initial_k: int,
    init_seed: int,
    schedule_seed: int,
    rounds: int,
) -> ExperimentSetup:
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not np.any(p > 0):
        raise ValueError("Provide one probability in [0, 1] per client and allow at least one to participate.")
    if not 1 <= initial_k <= len(dataset.X) or rounds < 1:
        raise ValueError("initial_k must be between 1 and the number of samples, and rounds must be positive.")

    clients = tuple(dataset.X[client_ids == g] for g in range(len(p)))
    if any(len(points) == 0 for points in clients):
        raise ValueError("A client has no samples. Check the partition or reduce n_clients.")
    local_candidates = np.vstack([
        kmeans_plusplus(points, n_clusters=initial_k, random_state=init_seed + g)[0]
        if len(points) > initial_k else points
        for g, points in enumerate(clients)
    ])
    initial_seeds = kmeans_plusplus(
        local_candidates, n_clusters=initial_k, random_state=init_seed + len(clients),
    )[0]
    return ExperimentSetup(dataset, client_ids, clients, initial_seeds, p, rounds, schedule_seed)


def prepare_visualization(
    *,
    data_seed: int = 11,
    init_seed: int = 11,
    schedule_seed: int = 12,
    rounds: int = 100,
    participation_probabilities: Sequence[float] = (1.0, 0.6, 0.2),
) -> ExperimentSetup:
    """Build the reconstructed three-client SD1 setup for Figure 3."""
    if len(participation_probabilities) != 3:
        raise ValueError("Figure 3 uses three clients.")
    raw, sizes = _sample_sd1(data_seed)
    dataset = _synthetic_data("SD1", raw, sizes)
    x, y = raw.T
    labels = dataset.y_true
    client_ids = np.select(
        [labels == 0, labels == 1, labels == 2],
        [np.where(y < 1, 0, 1), np.where(y >= 5, 0, 2), np.where(x < 5, 0, 1)],
        default=1,
    )
    return _assemble_setup(
        dataset, client_ids, participation_probabilities, initial_k=8,
        init_seed=init_seed, schedule_seed=schedule_seed, rounds=rounds,
    )


def prepare_trial(
    dataset: Dataset | str,
    *,
    seed: int = 11,
    n_clients: int = 5,
    rounds: int = 100,
    initial_k: int | None = None,
    participation_probabilities: Sequence[float] | None = None,
) -> ExperimentSetup:
    """Set up a benchmark trial with a feature-only non-IID K-means partition.

    With initial_k omitted, reproduce the performance evaluation protocol of
    drawing k uniformly from [k*, 2*k*] using the published reference k*. Pass
    initial_k explicitly to choose k without knowing the reference count.
    """
    if isinstance(dataset, str):
        dataset = load_dataset(dataset)
    if not 1 <= n_clients <= len(dataset.X):
        raise ValueError("n_clients must be between 1 and the number of samples.")

    rng = np.random.default_rng(seed)
    probabilities = rng.random(n_clients) if participation_probabilities is None else participation_probabilities
    if len(probabilities) != n_clients:
        raise ValueError("Provide one participation probability per client.")
    if initial_k is None:
        initial_k = int(rng.integers(dataset.paper_k, 2 * dataset.paper_k + 1))
    client_ids = KMeans(n_clusters=n_clients, n_init=10, random_state=seed).fit_predict(dataset.X)
    return _assemble_setup(
        dataset, client_ids, probabilities, initial_k=initial_k,
        init_seed=seed, schedule_seed=seed + 1, rounds=rounds,
    )
