from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from algorithms import kfed, get_clustering

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
print("训练设备：", DEVICE)

N_ROUNDS = 50
SEED = 6

LR = 0.01
LOCAL_STEPS = 10

DEVICE_COUNTS = [100, 200]
LOCAL_CLUSTER_COUNTS = [1, 2]

DATA_PATH = Path(__file__).resolve().parent / "dermamnist.npz"


def load_data():
    with np.load(DATA_PATH, allow_pickle=False) as data:
        train_x = data["train_images"]
        train_y = data["train_labels"].reshape(-1)

        test_x = data["test_images"]
        test_y = data["test_labels"].reshape(-1)

    print("训练集：", train_x.shape)
    print("测试集：", test_x.shape)

    return train_x, train_y, test_x, test_y

#分类模型
class Classifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 200),
            nn.ReLU(),
            nn.Linear(200, 7),
        )

    def forward(self, x):
        return self.head(self.features(x))


#构造旋转设备数据
def image_tensor(images, rotation):
    # images: N × 28 × 28 × 3
    images = np.rot90(
        images,
        k=rotation,
        axes=(1, 2),
    )

    # 转为 PyTorch 使用的 N × 3 × 28 × 28。
    images = np.ascontiguousarray(
        images.transpose(0, 3, 1, 2)
    )

    return torch.from_numpy(images).float().div_(255.0)


def build_clients(
    train_x, train_y, test_x, test_y,
    n_devices, local_k, seed
):
    rng = np.random.default_rng(seed)

    if local_k == 1:
        rotations = np.tile(
            np.arange(4), n_devices // 4
        ).reshape(n_devices, 1)

        rng.shuffle(rotations)

    else:
        rotations = np.array([
            rng.choice(4, size=local_k, replace=False)
            for _ in range(n_devices)
        ])

    parts = [
        {
            "train_x": [],
            "train_y": [],
            "test_x": [],
            "test_y": [],
        }
        for _ in range(n_devices)
    ]

    for rotation in range(4):
        owners = np.flatnonzero(
            np.any(rotations == rotation, axis=1)
        )

        if len(owners) == 0:
            raise ValueError("某个旋转方向没有对应设备。")

        train_chunks = np.array_split(
            rng.permutation(len(train_x)),
            len(owners),
        )

        test_chunks = np.array_split(
            rng.permutation(len(test_x)),
            len(owners),
        )

        for z, train_idx, test_idx in zip(
            owners, train_chunks, test_chunks
        ):
            client = parts[z]

            client["train_x"].append(
                image_tensor(train_x[train_idx], rotation)
            )
            client["train_y"].append(
                torch.as_tensor(
                    train_y[train_idx], dtype=torch.long
                )
            )

            client["test_x"].append(
                image_tensor(test_x[test_idx], rotation)
            )
            client["test_y"].append(
                torch.as_tensor(
                    test_y[test_idx], dtype=torch.long
                )
            )

    clients = [
        {
            key: torch.cat(value, dim=0)
            for key, value in client.items()
        }
        for client in parts
    ]

    return clients

def fit_routes(clients, local_k):
    train_features = [
        client["train_x"].flatten(1).numpy()
        for client in clients
    ]

    local_centers, global_centers = kfed(
        train_features,
        dev_k=local_k,
        k=4,
    )

    center_groups = get_clustering(
        local_centers,
        global_centers,
    ).reshape(len(clients), local_k)

    train_routes = []
    test_routes = []

    for z, client in enumerate(clients):
        local = local_centers[
            z * local_k:(z + 1) * local_k
        ]

        train_ids = get_clustering(
            train_features[z], local
        )

        test_ids = get_clustering(
            client["test_x"].flatten(1).numpy(),
            local,
        )

        train_routes.append(
            center_groups[z, train_ids]
        )
        test_routes.append(
            center_groups[z, test_ids]
        )

    return train_routes, test_routes

#本地训练和 IFCA 模型选择
@torch.no_grad()
def best_model(models, x, y):
    x = x.to(DEVICE)
    y = y.to(DEVICE)
    losses = []

    for model in models:
        model.eval()

        loss = nn.functional.cross_entropy(
            model(x), y
        )
        losses.append(loss.item())

    return int(np.argmin(losses))


def local_update(base_model, x, y):
    x = x.to(DEVICE)
    y = y.to(DEVICE)
    model = deepcopy(base_model)
    model.train()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LR,
    )

    for _ in range(LOCAL_STEPS):
        optimizer.zero_grad()

        loss = nn.functional.cross_entropy(
            model(x), y
        )

        loss.backward()
        optimizer.step()

    return model

def train_method(
    method, initial_models, clients,
    n_rounds, train_routes=None
):
    if method == "Global":
        models = deepcopy(initial_models[:1])
    else:
        models = deepcopy(initial_models)

    for round_id in range(n_rounds):
        sums = [{} for _ in models]
        counts = [0 for _ in models]

        for z, client in enumerate(clients):
            x = client["train_x"]
            y = client["train_y"]

            if method == "Global":
                routes = np.zeros(len(y), dtype=int)

            elif method == "IFCA":
                selected = best_model(models, x, y)

                routes = np.full(
                    len(y), selected, dtype=int
                )

            else:
                routes = train_routes[z]

            for group in np.unique(routes):
                group = int(group)

                indices = torch.as_tensor(
                    np.flatnonzero(routes == group),
                    dtype=torch.long,
                )

                updated = local_update(
                    models[group],
                    x[indices],
                    y[indices],
                )

                weight = len(indices)
                counts[group] += weight

                for name, value in updated.state_dict().items():
                    value = value.detach()

                    if name not in sums[group]:
                        sums[group][name] = (
                            value.clone() * weight
                        )
                    else:
                        sums[group][name].add_(
                            value, alpha=weight
                        )

        for group, model in enumerate(models):
            if counts[group] > 0:
                averaged = {
                    name: value / counts[group]
                    for name, value in sums[group].items()
                }

                model.load_state_dict(averaged)

        print(
            f"{method}: round "
            f"{round_id + 1}/{n_rounds}"
        )

    return models

@torch.no_grad()
def accuracy(
    method, models, clients, test_routes=None
):
    correct = 0
    total = 0

    for z, client in enumerate(clients):
        if method == "Global":
            routes = np.zeros(
                len(client["test_y"]), dtype=int
            )

        elif method == "IFCA":
            selected = best_model(
                models,
                client["train_x"],
                client["train_y"],
            )

            routes = np.full(
                len(client["test_y"]),
                selected,
                dtype=int,
            )

        else:
            routes = test_routes[z]

        for group in np.unique(routes):
            group = int(group)

            indices = torch.as_tensor(
                np.flatnonzero(routes == group),
                dtype=torch.long,
            )

            models[group].eval()

            test_x = client["test_x"][indices].to(DEVICE)
            test_y = client["test_y"][indices].to(DEVICE)

            predictions = models[group](
                test_x
            ).argmax(dim=1)

            correct += (
                predictions == test_y
            ).sum().item()

            total += len(indices)

    return 100.0 * correct / total

def main():
    n_rounds = N_ROUNDS

    if n_rounds <= 0:
        raise ValueError("训练轮数必须为正。")

    train_x, train_y, test_x, test_y = load_data()

    results = []

    for n_devices in DEVICE_COUNTS:
        for local_k in LOCAL_CLUSTER_COUNTS:
            print(
                f"\n设备数={n_devices}, "
                f"k'={local_k}"
            )

            np.random.seed(SEED)
            torch.manual_seed(SEED)

            clients = build_clients(
                train_x, train_y,
                test_x, test_y,
                n_devices=n_devices,
                local_k=local_k,
                seed=SEED,
            )

            initial_models = [
                Classifier().to(DEVICE) for _ in range(4)
            ]

            train_routes, test_routes = fit_routes(
                clients, local_k
            )

            scores = []

            for method in ["Global", "IFCA", "k-FED"]:
                models = train_method(
                    method,
                    initial_models,
                    clients,
                    n_rounds=n_rounds,
                    train_routes=train_routes,
                )

                score = accuracy(
                    method,
                    models,
                    clients,
                    test_routes=test_routes,
                )

                scores.append(score)

                print(
                    f"{method} 测试准确率："
                    f"{score:.2f}%"
                )

            results.append(
                [n_devices, local_k] + scores
            )

    print("\n设备数   k'   Global    IFCA   k-FED+FedAvg")

    for z, local_k, global_acc, ifca_acc, kfed_acc in results:
        print(
            f"{z:6d} {local_k:4d} "
            f"{global_acc:8.2f} "
            f"{ifca_acc:7.2f} "
            f"{kfed_acc:13.2f}"
        )


if __name__ == "__main__":
    main()