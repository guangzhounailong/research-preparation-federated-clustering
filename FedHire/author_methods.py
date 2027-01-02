"""Experiment 1 adapters. Load private copies so upstream repos and notebook imports stay intact."""
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile
import ast
import contextlib
import io
from types import FunctionType
import numpy as np
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
HIRE = HERE / "Fed-HIRE" / "opensource"
BASE = HERE / "upstream"
METHODS = ("Fed-SC", "NN-FC", "SFK", "FKDC", "Fed-HIRE")


def _load(path, source=None, **imports):
    """Isolate upstream scripts that share module names (utils, experiment, etc.)."""
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    vars(module).update(imports)
    text = path.read_text() if source is None else source
    exec(compile(text, str(path), "exec"), vars(module))
    return module


def _function(path, name):
    """Load one standalone author function without the script's unrelated imports."""
    source = path.read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return getattr(_load(path, ast.get_source_segment(source, node), np=np), name)


def _edit(text, old, new):
    if old not in text:
        raise RuntimeError(f"Upstream source changed. Cannot locate {old!r}")
    return text.replace(old, new)


# Keep the authors' objective, batching, fixed local/VCC seeds and inner stopping rules.
# Supply the server RNG explicitly, since MCPL and fed_hire ignore external seeds.
path = HIRE / "MultiClustering.py"
src = _edit(path.read_text(), "np.seterr(divide='ignore', invalid='ignore')", "")
src = _edit(src, "rng = np.random.default_rng()", "rng = np.random.default_rng(random_state)")
src = _edit(src, "def MCPL(X, rate, k_1):", "def MCPL(X, rate, k_1, rng, on_layer, patience=1):")
# Only change outer stopping. Keep the first layer and subsequent count changes.
src = _edit(src, "    epoch = 0", "    epoch = 0\n    unchanged = 0")
src = _edit(src, "            convergence = True\n        else:\n            Label.append(label)",
            "            unchanged += 1\n            convergence = unchanged >= patience\n"
            "        else:\n            unchanged = 0\n            Label.append(label)")
src = _edit(src, "_, label, length = _batch_cpl(X, rate, k)",
            "on_layer(epoch, k)\n        _, label, length = _batch_cpl(X, rate, k, rng)")
src = _edit(src, "    index = np.where(cluster_size > 0)[0]",
            "    else:\n        limits.append(stage())\n    index = np.where(cluster_size > 0)[0]")
src = _edit(src, "if iter > MAX_ITER:", "if iter > MAX_ITER and not convergence:\n            limits.append('final')")
# Capture the actual final assignment, including the author's tie-breaking and weights.
src = _edit(src, "    return predict\n", """    matched = (labelData == Centroid[predict]) & (w > 0)
    return predict, ~matched.any(axis=1)
""")
_mc_source = src  # Experiment 4 derives a memory-bounded copy of the same adapter.
mc = _load(path, src, limits=[])
vc_confuse = _function(HIRE / "federatedClustering.py", "vc_confuse")
purity = _function(HIRE / "experiment.py", "purity")


def _multi_start(encoded, k, rng, n_init, status):
    """Score each partition with the authors' normalized layer match weights."""
    if not isinstance(n_init, int) or n_init < 1:
        raise ValueError("kmodes_n_init must be a positive integer")
    scores, capped = [], []
    for i in range(n_init):
        status(f"Weighted K-modes {i+1}/{n_init}")
        before = len(mc.limits)
        labels, zero = mc.fed_hire(encoded, k, random_state=rng)
        if len(mc.limits) > before:
            capped.append(i + 1)
            del mc.limits[before:]
        # Count agreements with the modal value for each cluster and layer.
        # Ties in the mode yield the same count. Refit weights on final labels.
        matches = np.zeros(encoded.shape[1], dtype=np.int64)
        for group in np.unique(labels):
            block = encoded[labels == group]
            matches += [np.bincount(col).max() for col in block.T]
        score = float(matches @ matches / matches.sum())
        if not scores or score > scores[best]:
            best, prediction, selected_zero = i, labels, zero
        scores.append(score)
    if best + 1 in capped:
        mc.limits.append("final")
    return prediction, selected_zero, dict(kmodes_n_init=n_init, kmodes_selected=best + 1,
                            kmodes_scores=scores, kmodes_limit_starts=capped,
                            max_iter=mc.MAX_ITER)


def _fix_zero_matches(points, labels, zero):
    """One pass in original feature space using only nonzero matches as anchors."""
    fixed = labels.copy()
    if zero.any():
        groups = np.unique(labels[~zero])
        if not len(groups):
            raise ValueError("K-modes has no positive matches to anchor the correction")
        centers = np.stack([points[(labels == j) & ~zero].mean(axis=0) for j in groups])
        distances = np.linalg.norm(points[zero, None, :] - centers[None, :, :], axis=2)
        fixed[zero] = groups[distances.argmin(axis=1)]
    return fixed


def record_before_fix(info, y, order):
    """Evaluate original predictions after fitting and keep only scalars in CSV."""
    if "_before_fix" in info:
        info["purity_before_fix"] = float(purity(y[order], info.pop("_before_fix")))


def _local_prototypes(clients, k, cfg, status, use_acd):
    if (cfg["g_init"], cfg["tau_init"], cfg["delta"]) != (1, 1, 3):
        raise ValueError("Author implementation fixes g_init=tau_init=1 and delta=3")
    rate, ratio = cfg["learning_rate"], cfg["init_k_ratio"]
    mc.limits.clear()
    stage = "ACD"
    mc.stage = lambda: stage
    centers, local = [], []
    for i, x in enumerate(clients, 1):
        stage = ("ACD" if use_acd else "Local KMeans") + f" {i}/{len(clients)}"
        status(stage)
        if use_acd:
            c, y, _ = mc.FCPL(x, rate, ratio)
        else:
            # Scheme B uses the global class count, independent of Full's local partition.
            target = k
            model = KMeans(n_clusters=target, random_state=42,
                           n_init=1, max_iter=mc.MAX_ITER).fit(x)
            active, y = np.unique(model.labels_, return_inverse=True)
            if len(active) != target:
                raise ValueError(f"Client {i}: expected {target} nonempty clusters, got {len(active)}")
            c = model.cluster_centers_[active]
            if model.n_iter_ == mc.MAX_ITER:
                mc.limits.append(stage)
        centers.append(c)
        local.append(y)
    packets, ids = vc_confuse(centers)
    points = np.vstack(packets)
    # Reverse VCC and map the entire local clusterlet to the server label.
    lookup = [np.full(len(c), -1, dtype=int) for c in centers]
    for (i, j), pos in zip((p for block in ids for p in block), range(len(points)), strict=True):
        lookup[i][j] = pos
    if any((row < 0).any() for row in lookup):
        raise ValueError("Incomplete VCC mapping")
    proto = np.concatenate([row[y] for row, y in zip(lookup, local)])
    return points, proto, [len(c) for c in centers]


def fed_hire(clients, k, cfg, seed, status, *, use_acd=True, use_mhr=True):
    points, proto, local_k = _local_prototypes(clients, k, cfg, status, use_acd)
    if use_mhr:
        prediction, zero, server_info = _mhr_predict(points, k, cfg, seed, status)
    else:
        status("Server KMeans")
        model = KMeans(n_clusters=k, random_state=seed, n_init=cfg["kmodes_n_init"],
                       max_iter=mc.MAX_ITER).fit(points)
        prediction = model.labels_
        if model.n_iter_ == mc.MAX_ITER:
            mc.limits.append("Server KMeans")
        server_info = dict(layers=[], mhr_retries=0, unique_counts=[], max_iter=mc.MAX_ITER)
    pred = prediction[proto]
    if use_mhr:
        fixed = _fix_zero_matches(points, prediction, zero)
        server_info.update(_before_fix=pred, zero_prototypes=int(zero.sum()),
                           zero_samples=int(zero[proto].sum()),
                           changed_samples=int(np.count_nonzero(fixed[proto] != pred)))
        pred = fixed[proto]
    return pred, dict(local_k=local_k, n_prototypes=len(points),
                      iteration_limits=mc.limits.copy(), **server_info)


def _encode_mhr(points, k, cfg, seed, status):
    rate, ratio = cfg["learning_rate"], cfg["init_k_ratio"]
    stage = "MHR"
    mc.stage = lambda: stage
    rng = np.random.default_rng(seed)
    def on_layer(i, m):
        nonlocal stage
        stage = f"MHR {i} (k={m})"
        status(stage)

    # Keep ACD/VCC fixed. Advance the same RNG only when initialization is
    # impossible. Accept the first feasible encoding without evaluating Purity.
    max_attempts = cfg.get("mhr_max_attempts", 3)
    unique_counts = []
    for attempt in range(1, max_attempts + 1):
        layers, counts = mc.MCPL(points, rate, ratio, rng, on_layer, cfg.get("mhr_patience", 1))
        encoded = np.stack(layers, axis=1)
        unique_counts.append(len(np.unique(encoded, axis=0)))
        if unique_counts[-1] >= k:
            break
        status(f"MHR attempt {attempt}: {unique_counts[-1]} unique codes < k={k}")
    else:
        raise ValueError(f"MHR failed to initialize k={k}: unique counts {unique_counts}")

    return encoded, rng, dict(layers=counts, mhr_retries=attempt - 1, unique_counts=unique_counts)


def _mhr_predict(points, k, cfg, seed, status):
    encoded, rng, info = _encode_mhr(points, k, cfg, seed, status)
    prediction, zero, starts = _multi_start(encoded, k, rng, cfg.get("kmodes_n_init", 1), status)
    return prediction, zero, dict(**info, **starts)


# Fed-SC: SSC at both ends, as in demo.py. Remove the obsolete matplotlib test
# import and seed the initial eigensolver vector for reproducibility.
sc_root = BASE / "Fed-SC"
path = sc_root / "model/SCs.py"
src = _edit(path.read_text(), "from matplotlib import test", "")
src = _edit(src, "k=r, sigma=None", "k=r, v0=np.random.standard_normal(self.W.shape[0]), sigma=None")
src = _edit(src, "lambda1=lam, lambda2=0", "lambda1=lam, lambda2=0, numThreads=1")
src = _edit(src, "        print()\n        print(len(self.svd.singular_values_))", "")
sc = _load(path, src)
path = sc_root / "utils.py"
src = _edit(path.read_text(), "from metrics import clustering_accuracy, connectivity", "")
# A singleton has a one-vector basis and no singular-value gap.
src = _edit(src, "    svd.fit(A)", "    if np.all(A == A[0]):\n        return normalize(A[:1])\n    svd.fit(A)")
utils = _load(path, src)
path = sc_root / "model/fed_sc.py"
src = _edit(path.read_text(), "from utils import resample, test_partition, get_taps", "")
src = _edit(src, "progressbar.progressbar(L)", "L").replace('""" The python', 'r""" The python')
sc_fed = _load(path, src, resample=utils.resample, test_partition=utils.test_partition,
               get_taps=utils.get_taps)


def fed_sc(clients, k, status):
    local_k = []

    class LocalSSC(sc.SSC):
        def fit(self, x):
            status(f"SSC {len(local_k)+1}/{len(clients)}")
            self.svd.set_params(n_components=min(60, len(x)))
            super().fit(x)
            local_k.append(len(np.unique(self.labels_)))

    class ServerSSC(sc.SSC):
        def fit(self, x):
            status("Server SSC")
            if len(x) < k:
                raise ValueError("Fewer server samples than target k")
            if len(x) == k:
                # With k=n the full spectral embedding yields n singleton clusters.
                self.labels_ = np.arange(k)
            else:
                super().fit(x)

    # Author diagnostics read labels. Use placeholders so no truth enters fit or sampling.
    rows = [dict(data=x.astype(float), label=np.zeros(len(x), dtype=int)) for x in clients]
    with contextlib.redirect_stdout(io.StringIO()):
        pred, _ = sc_fed.fed_sc(LocalSSC(), ServerSSC(n_cluster=k), rows,
                                maximal_dim=min(15, clients[0].shape[1]))
    return pred, dict(local_k=local_k, n_prototypes=sum(local_k))


def _wang_methods():
    # Both repositories use utils.py, self-import it and return only metrics.
    # Retain the authors' clustering functions and intercept raw assignments before evaluation.
    path = BASE / "nnfc/codes/utils.py"
    nn = path.read_text().expandtabs(8)
    archive = BASE / "FKDC/federatedclustering.zip"
    with ZipFile(archive) as z:
        fk = z.read("federatedclustering/FKDC/utils.py").decode().replace("\r\n", "\n")
    # Exact maximum over pairwise positive ratios, without materializing O((nd)^2) values.
    start = nn.index("        for i in arr:")
    end = nn.index("        # generate laplacian noises", start)
    nn = nn[:start] + """        scale = 0.0 if arr.min() == 0 else minvalue / (1.01 * (arr.max() / arr.min()))
""" + nn[end:]
    nn = _edit(nn, "math.log(2 * (noise[i][j]))", "math.log(2 * noise[i][j]) if noise[i][j] else 0.0")
    fk = _edit(fk, "n_clusters = 10", "n_clusters = min(10, len(lodata))")
    modules = []
    for name, src in [(path, nn), (archive, fk)]:
        src = _edit(src, "from utils import *", "")
        src = _edit(src, "import matplotlib.pyplot as plt", "")
        src = _edit(src, "from numpy import *", "")
        # SNN tests membership across the full buffer. Fill unused entries with -1.
        src = _edit(src, "empty([n, n, k], int)", "full([n, n, k], -1, int)")
        src = _edit(src, "    arr = np.array(idx)", "    return np.array(idx)")
        src = _edit(src, "load_dataset(data_path)", "data_path")
        modules.append(_load(name, src))
    return modules[0].nnfc, modules[1].fkmeans, modules[1].results


nnfc, sfk, fkdc = _wang_methods()


def wang(method, clients, k, status):
    # Only the cardinality of true_label is used. No sample labels are needed.
    data = dict(full_data=np.vstack(clients), true_label=np.arange(k),
                eachlable=[[] for _ in clients], order=range(len(clients)))
    data.update({f"client_{i}": x for i, x in enumerate(clients)})
    local_k = []

    fn = {"SFK": sfk, "FKDC": fkdc, "NN-FC": nnfc}[method]

    def kmeans(n_clusters):
        if len(local_k) == len(clients):
            status("server")
        else:
            local_k.append(n_clusters)
            status(f"K-means {len(local_k)}/{len(clients)}")
        return KMeans(n_clusters=n_clusters)

    # Keep the authors' KMeans defaults and isolate the per-run progress callback.
    run = FunctionType(fn.__code__, dict(fn.__globals__, KMeans=kmeans))
    pred = run(data) - 1
    return pred, dict(local_k=local_k, n_prototypes=sum(local_k))


def predict(method, clients, k_star, config, seed, status=lambda msg: None):
    """Return predictions in client order. Keep evaluation labels out of all methods."""
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        if method == "Fed-HIRE":
            return fed_hire(clients, k_star, config, seed, status)
        if method == "Fed-SC":
            return fed_sc(clients, k_star, status)
        return wang(method, clients, k_star, status)
    finally:
        np.random.set_state(state)
