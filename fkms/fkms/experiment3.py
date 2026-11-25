from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from algorithms import (
    awasthisheffet,
    get_clustering,
    kmeans_pp,
    kfed,
)


K = 60
K_PRIMES = [2, 4, 6]

Z = 35
SEED = 6
N_ROUNDS = 50

np.random.seed(SEED)
rng = np.random.default_rng(SEED)

data_path = Path(__file__).resolve().parent / "dermamnist.csv"
data = pd.read_csv(data_path)

A = data.iloc[:, :-1].to_numpy()

print("数据形状：", A.shape)

if Z * min(K_PRIMES) <= K:
    raise ValueError("设备数不足以满足原始 kfed 的中心数量要求。")

def partition_cost(A, labels):
    cost = 0.0

    for cluster_id in np.unique(labels):
        points = A[labels == cluster_id]
        center = points.mean(axis=0)
        cost += np.square(points - center).sum()

    return float(cost)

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

    # 先覆盖全部参照簇。
    for r in rng.permutation(global_k):
        candidates = [
            z for z in range(n_devices)
            if len(device_clusters[z]) < local_k
        ]

        z = int(rng.choice(candidates))
        device_clusters[z].add(int(r))
        owners_count[r] += 1

    # 补齐每台设备包含的参照簇。
    for z in rng.permutation(n_devices):
        while len(device_clusters[z]) < local_k:
            candidates = [
                r for r in range(global_k)
                if r not in device_clusters[z]
                and owners_count[r] < cluster_sizes[r]
            ]

            if not candidates:
                raise ValueError("无法完成非空结构化划分。")

            r = int(rng.choice(candidates))
            device_clusters[z].add(r)
            owners_count[r] += 1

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

    assigned = np.sort(np.concatenate(device_indices))
    assert np.array_equal(
        assigned, np.arange(len(oracle_labels))
    )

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

def distributed_kmeans(
    A, device_indices, initial_centers, n_rounds
):
    centers = initial_centers.copy()
    k, d = centers.shape

    history = []

    for t in range(n_rounds):
        global_sums = np.zeros((k, d), dtype=A.dtype)
        global_counts = np.zeros(k, dtype=np.int64)

        labels_all = np.empty(len(A), dtype=int)

        # 各设备使用同一组当前全局中心。
        for indices in device_indices:
            points = A[indices]
            labels = get_clustering(points, centers)

            local_sums = np.zeros((k, d), dtype=A.dtype)
            np.add.at(local_sums, labels, points)

            local_counts = np.bincount(labels, minlength=k)

            # 模拟服务器汇总上传的统计量。
            global_sums += local_sums
            global_counts += local_counts

            labels_all[indices] = labels

        # 汇总后更新全局中心，计作一轮通信。
        occupied = global_counts > 0

        centers[occupied] = (
            global_sums[occupied]
            / global_counts[occupied, None]
        )

        # 空簇保留上一轮中心。
        cost = partition_cost(A, labels_all)
        history.append(cost)

        print(
            f"distributed k-means: "
            f"round={t + 1}, cost={cost:.6f}"
        )

    return centers, np.array(history)
oracle_centers, oracle_model = awasthisheffet(A, K)
oracle_labels = oracle_model.labels_

if len(np.unique(oracle_labels)) != K:
    raise ValueError("参照聚类没有产生 K 个非空簇。")

partitions = {}

for local_k in K_PRIMES:
    partitions[local_k] = make_structured_partition(
        oracle_labels,
        n_devices=Z,
        local_k=local_k,
        global_k=K,
        rng=rng,
    )

# 分布式基线的初始化。
initial_centers = kmeans_pp(A, K)

distributed_centers, distributed_costs = distributed_kmeans(
    A,
    device_indices=partitions[K_PRIMES[0]],
    initial_centers=initial_centers,
    n_rounds=N_ROUNDS,
)

# 每个 k' 的 k-FED 只运行一次。
kfed_costs = {}

for local_k in K_PRIMES:
    cost = federated_cost(
        A,
        device_indices=partitions[local_k],
        local_k=local_k,
        global_k=K,
    )

    kfed_costs[local_k] = cost

    print(f"k-FED: k'={local_k}, cost={cost:.6f}")

rounds = np.arange(1, N_ROUNDS + 1)

plt.plot(
    rounds,
    distributed_costs,
    color="tab:blue",
    label="naive distributed k-means",
)

colors = ["tab:orange", "tab:green", "tab:red"]

for local_k, color in zip(K_PRIMES, colors):
    plt.hlines(
        y=kfed_costs[local_k],
        xmin=1,
        xmax=N_ROUNDS,
        colors=color,
        linestyles=":",
        label=f"k-FED, k'/k={local_k}/{K}",
    )

plt.xlabel("# communication rounds")
plt.ylabel("k-means cost")
plt.title("DermaMNIST")
plt.legend()

plt.tight_layout()
plt.show()