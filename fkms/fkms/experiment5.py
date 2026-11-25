from copy import deepcopy

import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

import experiment4 as base
from algorithms import kfed, get_clustering


DEVICE = base.DEVICE
SEED = base.SEED

N_DEVICES = 500
LOCAL_K = 2

# 仅控制评估时的内存用量，不改变损失定义。
EVAL_BATCH = 256

def partition_two_classes(labels, n_devices, alpha, seed):
    rng = np.random.default_rng(seed)

    classes = np.unique(labels)

    members = {
        int(r): np.flatnonzero(labels == r)
        for r in classes
    }

    targets = [set() for _ in range(n_devices)]
    uses = {int(r): 0 for r in classes}

    # 确保全部疾病类别得到覆盖。
    for raw_r in rng.permutation(classes):
        r = int(raw_r)

        available = [
            z for z in range(n_devices)
            if len(targets[z]) < 2
        ]

        owner = int(rng.choice(available))
        targets[owner].add(r)
        uses[r] += 1

    # 每台设备恰好得到两个不同类别。
    for owner in rng.permutation(n_devices):
        while len(targets[owner]) < 2:
            available = [
                int(r) for r in classes
                if int(r) not in targets[owner]
                and uses[int(r)] < len(members[int(r)])
            ]

            if not available:
                raise ValueError("无法完成两个非空类别的分配。")

            remaining = np.array([
                len(members[r]) - uses[r]
                for r in available
            ], dtype=float)

            r = int(rng.choice(
                available,
                p=remaining / remaining.sum(),
            ))

            targets[owner].add(r)
            uses[r] += 1

    parts = [[] for _ in range(n_devices)]

    for raw_r in classes:
        r = int(raw_r)

        owners = [
            z for z in range(n_devices)
            if r in targets[z]
        ]

        indices = rng.permutation(members[r])

        weights = rng.pareto(alpha, len(owners)) + 1.0

        if not np.isfinite(weights).all():
            raise ValueError("幂律指数导致非有限分配权重。")

        weights /= weights.max()

        # 先各分一个，再分配剩余样本。
        sizes = 1 + rng.multinomial(
            len(indices) - len(owners),
            weights / weights.sum(),
        )

        chunks = np.split(
            indices,
            np.cumsum(sizes)[:-1],
        )

        for owner, chunk in zip(owners, chunks):
            parts[owner].append(chunk)

    parts = [
        rng.permutation(np.concatenate(p))
        for p in parts
    ]

    assigned = np.sort(np.concatenate(parts))

    assert np.array_equal(
        assigned, np.arange(len(labels))
    )

    assert all(
        len(np.unique(labels[indices])) == 2
        for indices in parts
    )

    return parts

def make_client_groups(clients, global_k):
    features = [
        client["train_x"].flatten(1).numpy()
        for client in clients
    ]

    local_centers, global_centers = kfed(
        features,
        dev_k=LOCAL_K,
        k=global_k,
    )

    mapping = get_clustering(
        local_centers,
        global_centers,
    ).reshape(len(clients), LOCAL_K)

    groups = []

    for z, client_features in enumerate(features):
        local = local_centers[
            z * LOCAL_K:(z + 1) * LOCAL_K
        ]

        local_labels = get_clustering(
            client_features, local
        )

        global_labels = mapping[z, local_labels]

        groups.append(set(global_labels.tolist()))

    return groups

@torch.no_grad()
def mean_loss(model, x, y):
    model.eval()
    total_loss = 0.0

    for start in range(0, len(y), EVAL_BATCH):
        batch_x = x[
            start:start + EVAL_BATCH
        ].to(DEVICE)

        batch_y = y[
            start:start + EVAL_BATCH
        ].to(DEVICE)

        total_loss += nn.functional.cross_entropy(
            model(batch_x),
            batch_y,
            reduction="sum",
        ).item()

    return total_loss / len(y)

def choose_clients(
    policy, model, clients, probabilities,
    m, d, groups, rng
):
    if policy == "random":
        return rng.choice(
            len(clients),
            size=m,
            replace=False,
            p=probabilities,
        ).tolist()

    pool = rng.choice(
        len(clients),
        size=d,
        replace=False,
        p=probabilities,
    )

    # 随机打破相同损失的排序平局。
    ranked = rng.permutation(pool).tolist()

    losses = {
        z: mean_loss(
            model,
            clients[z]["train_x"],
            clients[z]["train_y"],
        )
        for z in ranked
    }

    ranked.sort(
        key=lambda z: losses[z],
        reverse=True,
    )

    if policy == "pow-d":
        return ranked[:m]

    selected = []
    covered = set()

    for z in ranked:
        if groups[z].isdisjoint(covered):
            selected.append(z)
            covered.update(groups[z])

            if len(selected) == m:
                return selected

    # 不足时补足，避免参与设备数不同。
    for z in ranked:
        if z not in selected:
            selected.append(z)

            if len(selected) == m:
                break

    return selected

def client_update(model, client, batch_size, rng):
    updated = deepcopy(model)
    updated.train()

    optimizer = torch.optim.SGD(
        updated.parameters(),
        lr=base.LR,
    )

    n_samples = len(client["train_y"])

    for _ in range(base.LOCAL_STEPS):
        indices = rng.choice(
            n_samples,
            size=min(batch_size, n_samples),
            replace=False,
        )

        indices = torch.as_tensor(
            indices, dtype=torch.long
        )

        x = client["train_x"][indices].to(DEVICE)
        y = client["train_y"][indices].to(DEVICE)

        optimizer.zero_grad()

        loss = nn.functional.cross_entropy(
            updated(x), y
        )

        loss.backward()
        optimizer.step()

    return updated

def run_strategy(
    policy, initial_model, clients, groups,
    train_x, train_y,
    m, d, n_rounds, batch_size
):
    model = deepcopy(initial_model)
    selection_rng = np.random.default_rng(SEED)

    probabilities = np.array([
        len(client["train_y"])
        for client in clients
    ], dtype=float)

    probabilities /= probabilities.sum()

    history = []

    for round_id in range(n_rounds):
        selected = choose_clients(
            policy,
            model,
            clients,
            probabilities,
            m,
            d,
            groups,
            selection_rng,
        )

        sums = {}

        for z in selected:
            update_rng = np.random.default_rng(
                [SEED, round_id, z]
            )

            updated = client_update(
                model,
                clients[z],
                batch_size,
                update_rng,
            )

            for name, value in updated.state_dict().items():
                value = value.detach()

                if name not in sums:
                    sums[name] = value.clone()
                else:
                    sums[name].add_(value)

        model.load_state_dict({
            name: value / len(selected)
            for name, value in sums.items()
        })

        loss = mean_loss(
            model, train_x, train_y
        )
        history.append(loss)

        print(
            f"{policy}: "
            f"round={round_id + 1}/{n_rounds}, "
            f"training_loss={loss:.6f}"
        )

    return np.array(history)

def main():
    n_rounds = int(input("训练通信轮数："))
    m = int(input("每轮参与设备数 m："))
    d = int(input("候选设备数 d："))
    global_k = int(input("k-FED 全局簇数："))
    alpha = float(input("Pareto 分配指数 alpha："))
    batch_size = int(input("本地 SGD batch size："))

    if not 1 <= m <= d <= N_DEVICES:
        raise ValueError("必须满足 1 <= m <= d <= 500。")

    if not 2 <= global_k < N_DEVICES * LOCAL_K:
        raise ValueError("聚类数必须满足 2 <= k < 1000。")

    if (
        n_rounds <= 0
        or batch_size <= 0
        or not np.isfinite(alpha)
        or alpha <= 0
    ):
        raise ValueError("轮数、batch size 和 alpha 必须为正。")

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    with np.load(base.DATA_PATH, allow_pickle=False) as data:
        raw_x = data["train_images"]
        labels = data["train_labels"].reshape(-1)

    indices_by_client = partition_two_classes(
        labels,
        n_devices=N_DEVICES,
        alpha=alpha,
        seed=SEED,
    )

    # 不旋转，仍使用实验四的像素转换。
    train_x = base.image_tensor(raw_x, 0)
    train_y = torch.as_tensor(
        labels, dtype=torch.long
    )

    clients = [
        {
            "train_x": train_x[indices],
            "train_y": train_y[indices],
        }
        for indices in indices_by_client
    ]

    print(
        "设备样本量范围：",
        min(len(c["train_y"]) for c in clients),
        max(len(c["train_y"]) for c in clients),
    )

    groups = make_client_groups(
        clients, global_k
    )

    initial_model = base.Classifier().to(DEVICE)

    histories = {}

    for policy in [
        "random",
        "pow-d",
        "pow-d+k-FED",
    ]:
        histories[policy] = run_strategy(
            policy,
            initial_model,
            clients,
            groups,
            train_x,
            train_y,
            m,
            d,
            n_rounds,
            batch_size,
        )

    rounds = np.arange(1, n_rounds + 1)

    styles = {
        "random": "--",
        "pow-d": "-.",
        "pow-d+k-FED": "-",
    }

    for policy, history in histories.items():
        plt.plot(
            rounds,
            history,
            styles[policy],
            label=policy,
        )

    plt.xlabel("# training communication rounds")
    plt.ylabel("Training Loss")
    plt.title("DermaMNIST")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()