from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from algorithms import awasthisheffet, get_clustering, kfed


K = 60
K_PRIMES = [3, 4, 5]

Z = 25
SEED = 66

np.random.seed(SEED)
rng = np.random.default_rng(SEED)

data_path = Path(__file__).resolve().parent / "dermamnist.csv"
data = pd.read_csv(data_path)

# 最后一列是类别标签，不作为聚类特征。
A = data.iloc[:, :-1].to_numpy()

print("数据形状：", A.shape)

if Z <= 0:
    raise ValueError("设备数必须为正。")

# 原始 kfed 实现要求上传的本地中心总数严格大于 K。
if Z * min(K_PRIMES) <= K:
    raise ValueError("设备数过少，无法满足原始 kfed 的中心数量要求。")

# IID 情况下每台设备要执行 K-means，需有足够的数据点。
if len(A) // Z < K:
    raise ValueError("设备数过多，IID 划分后每台设备不足 K 个点。")

def partition_cost(A, labels):
    cost = 0.0

    for cluster_id in np.unique(labels):
        points = A[labels == cluster_id]
        center = points.mean(axis=0)
        cost += np.square(points - center).sum()

    return float(cost)

oracle_centers, oracle_model = awasthisheffet(A, K)

oracle_labels = oracle_model.labels_
phi_star = partition_cost(A, oracle_labels)

if len(np.unique(oracle_labels)) != K:
    raise ValueError("集中式聚类没有产生 K 个非空簇。")

print("参照聚类代价 phi*：", phi_star)

def make_iid_partition(n_samples, n_devices, rng):
    shuffled_indices = rng.permutation(n_samples)

    return [
        indices.copy()
        for indices in np.array_split(shuffled_indices, n_devices)
    ]

def make_structured_partition(
    oracle_labels, n_devices, local_k, global_k, rng
):
    members = [
        np.flatnonzero(oracle_labels == r)
        for r in range(global_k)
    ]

    cluster_sizes = np.array([len(indices) for indices in members])
    device_clusters = [set() for _ in range(n_devices)]
    owners_count = np.zeros(global_k, dtype=int)

    # 先确保每个参照簇至少分配给一台设备。
    for r in rng.permutation(global_k):
        candidates = [
            z for z in range(n_devices)
            if len(device_clusters[z]) < local_k
        ]

        z = int(rng.choice(candidates))
        device_clusters[z].add(int(r))
        owners_count[r] += 1

    # 补齐每台设备的参照簇数量。
    for z in rng.permutation(n_devices):
        while len(device_clusters[z]) < local_k:
            candidates = [
                r for r in range(global_k)
                if r not in device_clusters[z]
                and owners_count[r] < cluster_sizes[r]
            ]

            if not candidates:
                raise ValueError(
                    "当前设备数与簇大小无法完成非空结构化划分。"
                )

            r = int(rng.choice(candidates))
            device_clusters[z].add(r)
            owners_count[r] += 1

    # 将每个参照簇的数据分给包含它的设备。
    device_parts = [[] for _ in range(n_devices)]

    for r in range(global_k):
        owners = [
            z for z in range(n_devices)
            if r in device_clusters[z]
        ]

        shuffled = rng.permutation(members[r])
        pieces = np.array_split(shuffled, len(owners))

        for z, piece in zip(owners, pieces):
            device_parts[z].append(piece)

    device_indices = [
        rng.permutation(np.concatenate(parts))
        for parts in device_parts
    ]

    # 检查所有样本恰好使用一次。
    assigned = np.sort(np.concatenate(device_indices))
    assert np.array_equal(
        assigned, np.arange(len(oracle_labels))
    )

    # 检查每台设备确实包含 local_k 个参照簇。
    for indices in device_indices:
        assert len(np.unique(oracle_labels[indices])) == local_k

    return device_indices

def federated_cost(A, device_indices, local_k, global_k):
    x_dev = [A[indices] for indices in device_indices]

    local_centers, global_centers = kfed(
        x_dev,
        dev_k=local_k,
        k=global_k,
    )

    center_to_global = get_clustering(
        local_centers, global_centers
    ).reshape(len(device_indices), local_k)

    global_labels = np.empty(len(A), dtype=int)

    for z, indices in enumerate(device_indices):
        start = z * local_k
        stop = start + local_k

        local_labels = get_clustering(
            A[indices],
            local_centers[start:stop],
        )

        global_labels[indices] = center_to_global[z, local_labels]

    return partition_cost(A, global_labels)

iid_indices = make_iid_partition(len(A), Z, rng)

phi_iid = federated_cost(
    A,
    iid_indices,
    local_k=K,
    global_k=K,
)

print("IID 聚类代价 phi(k)：", phi_iid)

denominator = phi_iid - phi_star

if denominator == 0:
    raise ZeroDivisionError(
        "IID 代价等于参照代价，论文中的比值无法计算。"
    )

ratios = []

for local_k in K_PRIMES:
    structured_indices = make_structured_partition(
        oracle_labels,
        n_devices=Z,
        local_k=local_k,
        global_k=K,
        rng=rng,
    )

    phi_structured = federated_cost(
        A,
        structured_indices,
        local_k=local_k,
        global_k=K,
    )

    ratio = (
        (phi_structured - phi_star)
        / denominator
    )

    ratios.append(ratio)

    print(
        f"k'={local_k}, "
        f"phi(k')={phi_structured:.6f}, "
        f"ratio={ratio:.6f}"
    )

plt.plot(K_PRIMES, ratios, marker="*", color="deepskyblue")

plt.xticks(K_PRIMES)
plt.xlabel(r"$k'\;(k=60)$")
plt.ylabel(
    r"$\frac{\phi(k')-\phi^*}{\phi(k)-\phi^*}$"
)
plt.title("DermaMNIST")

plt.tight_layout()
plt.show()