"""Shared defaults and deterministic client partition for the Fed-HIRE notebook."""
import numpy as np
from sklearn.cluster import KMeans

DEFAULT_CONFIG = {
    "n_clients": 10, "alpha": 3, "split_seed": 42,
    "learning_rate": 0.0001, "g_init": 1, "tau_init": 1,
    "init_k_ratio": 0.5,  # ACD 乘本地样本数，MHR 乘服务器收到的原型总数
    "kmodes_n_init": 10,  # 固定 MHR 编码后重复初始化，设为 1 可恢复单次初始化
    "mhr_patience": 3,  # MHR 连续三次簇数不变才停止，变化后重新计数
    "mhr_max_attempts": 3,  # 本地保护：编码不足时最多额外尝试两次
    "delta": 3, "n_runs": 10, "metric": "Purity",
}


def split_clients(X, cfg):
    L, alpha, seed = cfg["n_clients"], cfg["alpha"], cfg["split_seed"]
    count = L * alpha
    if alpha < 2 or count > len(X):
        raise ValueError("检查客户端数量和每个客户端的平均碎片数")
    model = KMeans(n_clusters=count, random_state=seed, n_init="auto",
                   init="k-means++", max_iter=300, algorithm="lloyd")
    fragment = model.fit_predict(X)
    assert len(np.unique(fragment)) == count

    rng = np.random.RandomState(seed)
    sizes = rng.choice([alpha - 1, alpha, alpha + 1], size=L)
    while sizes.sum() != count:
        sizes = rng.choice([alpha - 1, alpha, alpha + 1], size=L)
    groups = np.split(rng.permutation(count), sizes.cumsum()[:-1])
    rows = [np.flatnonzero(np.isin(fragment, group)) for group in groups]

    # 每个原始行号恰好出现一次，保留取值相同的不同记录
    np.testing.assert_array_equal(np.sort(np.concatenate(rows)), np.arange(len(X)))
    assert all(len(idx) > 0 for idx in rows)
    return rows, fragment
