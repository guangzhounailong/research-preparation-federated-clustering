# 实验四 · Personalized Federated Learning (Table 2)
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

exp4_cwd = Path.cwd()
EXP4_ROOT = next(p for p in (exp4_cwd, exp4_cwd / "kfed", exp4_cwd / "Code/kfed")
                 if (p / "kfed/fkms/algorithms.py").is_file())
EXP4_RAW = EXP4_ROOT.parent / "Preparation/data/MNIST/raw"
EXP4_RESULTS = EXP4_ROOT / "results"
exp4_source = EXP4_ROOT / "kfed/fkms/algorithms.py"
exp4_spec = importlib.util.spec_from_file_location("kfed_exp4", exp4_source)
exp4_author = importlib.util.module_from_spec(exp4_spec)
exp4_spec.loader.exec_module(exp4_author)

EXP4 = {
    # §4.2.2 Table 2 和附录 B.1，四个旋转方向对应四个全局簇
    "settings": [[100, 1], [200, 1], [100, 2], [200, 2]],
    "hidden": 200, "lr": 0.01, "local_steps": 10,
    # 本地设定，所有设备参与，按样本数加权，固定轮数停止
    "rounds": 10, "batch_size": 50, "seed": 66,
    "device": "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu",
}
EXP4_METHODS = ["Global", "IFCA", "k-FED"]


def exp4_mnist(split):
    n = {"train": 60000, "t10k": 10000}[split]
    images = EXP4_RAW / f"{split}-images-idx3-ubyte"
    labels = EXP4_RAW / f"{split}-labels-idx1-ubyte"
    if (np.fromfile(images, ">u4", count=4).tolist() != [2051, n, 28, 28] or
            np.fromfile(labels, ">u4", count=2).tolist() != [2049, n]):
        raise ValueError(f"MNIST IDX 文件头异常 {split}")
    x = torch.from_numpy(np.fromfile(images, np.uint8, offset=16)).reshape(n, 1, 28, 28)
    y = torch.from_numpy(np.fromfile(labels, np.uint8, offset=8)).reshape(n).long()
    # 每张原图生成四个角度，行号 = 旋转次数 * n + 原图编号。分类目标始终为数字。
    return torch.cat([torch.rot90(x, r, (-2, -1)) for r in range(4)]), y.repeat(4)

def exp4_partition(train, test, devices, q, seed):
    rng = np.random.default_rng([seed, devices, q])
    if q not in (1, 2) or devices * q % 4 or devices * q <= 4:
        raise ValueError("每台设备需含 1 或 2 个方向，且四个方向的持有者数量相同且大于 1")
    angles = np.stack([rng.permutation(4) for _ in range(devices * q // 4)]).reshape(devices, q)
    rng.shuffle(angles)

    def split_ids(n):
        parts = [[] for _ in range(devices)]
        for r in range(4):
            owners = np.flatnonzero((angles == r).any(axis=1))
            chunks = np.array_split(r * n + rng.permutation(n), len(owners))
            for i, chunk in zip(owners, chunks):
                parts[i].append(chunk)
        ids = np.stack([rng.permutation(np.concatenate(part)) for part in parts])
        if not np.array_equal(np.sort(ids.ravel()), np.arange(4 * n)):
            raise ValueError("旋转后的样本有遗漏或重复分配")
        return ids

    return angles, split_ids(len(train[0]) // 4), split_ids(len(test[0]) // 4)

def exp4_cluster(train_x, test_x, train_ids, test_ids, q, seed):
    def features(x, ids):
        return x.numpy()[ids].reshape(len(ids), 784).astype(np.float32) / 255

    data = [features(train_x, ids) for ids in train_ids]
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        with threadpool_limits(limits=1):
            local, centers = exp4_author.kfed(data, dev_k=q, k=4)
    finally:
        np.random.set_state(state)

    # 固定局部簇到全局模型的映射。训练和测试样本都先匹配训练集局部中心。
    nearest = exp4_author.get_clustering
    mapping = nearest(local, centers).reshape(len(data), q)
    local = local.reshape(len(data), q, 784)
    train_group = np.stack([m[nearest(x, c)] for x, c, m in zip(data, local, mapping)])
    test_group = np.stack([m[nearest(features(test_x, ids), c)]
                           for ids, c, m in zip(test_ids, local, mapping)])
    return dict(local=local, centers=centers, mapping=mapping,
                train_group=train_group, test_group=test_group)

def exp4_cnn(hidden):
    # 本地补充卷积结构。分类器只有一个 200 单元的全连接隐藏层。
    return nn.Sequential(
        nn.Conv2d(1, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 7 * 7, hidden), nn.ReLU(), nn.Linear(hidden, 10),
    )

def exp4_batch(data, ids, device):
    x, y = data
    return x[ids].to(device, dtype=torch.float32).div_(255), y[ids].to(device)

@torch.no_grad()
def exp4_select(models, train, train_ids, device):
    # IFCA 按每台设备全部训练样本的平均交叉熵选一个模型。
    losses = []
    ids = train_ids.ravel()
    with tqdm(total=len(models) * len(ids), desc="IFCA 训练集分组", unit="img", leave=False) as bar:
        for model in models:
            model.eval()
            chunks = []
            for start in range(0, len(ids), 256):
                x, y = exp4_batch(train, ids[start:start+256], device)
                chunks.append(nn.functional.cross_entropy(model(x), y, reduction="none"))
                bar.update(len(x))
            losses.append(torch.cat(chunks).view(train_ids.shape).mean(dim=1))
    scores = torch.stack(losses)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("IFCA 出现非有限损失")
    return scores.argmin(dim=0).cpu().numpy()

def exp4_groups(method, models, train, split, device, testing=False):
    ids = split["test_ids" if testing else "train_ids"]
    if method == "k-FED":
        return split["test_group" if testing else "train_group"]
    if method == "Global":
        return np.zeros_like(ids)
    chosen = exp4_select(models, train, split["train_ids"], device)
    return np.broadcast_to(chosen[:, None], ids.shape)

def exp4_round(models, worker, optimizer, train, ids, groups, step, cfg, progress):
    # 一轮内所有客户端从同一份服务器快照出发。k-FED 每个非空的设备子集独立训练。
    totals = [[torch.zeros_like(p) for p in model.parameters()] for model in models]
    counts, clients = [0] * len(models), [0] * len(models)
    worker.train()
    loss_total, loss_count = 0.0, 0
    for i, (rows, targets) in enumerate(zip(ids, groups)):
        rng = np.random.default_rng([cfg["seed"], step, i])
        for j in np.unique(targets):
            subset = rows[targets == j]
            worker.load_state_dict(models[j].state_dict())
            draws = rng.choice(subset, size=(cfg["local_steps"], cfg["batch_size"]), replace=True)
            for batch in draws:
                x, y = exp4_batch(train, batch, cfg["device"])
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(worker(x), y)
                loss_total += float(loss.detach()) * len(batch)
                loss_count += len(batch)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                for acc, p in zip(totals[j], worker.parameters()):
                    acc.add_(p, alpha=len(subset))
            counts[j] += len(subset)
            clients[j] += 1
        progress.update(1)

    if sum(counts) != ids.size:
        raise ValueError("参与 FedAvg 的样本数与训练集不符")
    with torch.no_grad():
        for model, total, n in zip(models, totals, counts):
            if n:  # 没有收到更新的模型保留原参数
                for p, acc in zip(model.parameters(), total):
                    p.copy_(acc.div_(n))
                if not torch.stack([p.isfinite().all() for p in model.parameters()]).all():
                    raise FloatingPointError("FedAvg 参数非有限")
    return dict(round=step, samples=counts, clients=clients, active=sum(n > 0 for n in counts), train_batch_loss=loss_total / loss_count)

@torch.no_grad()
def exp4_evaluate(models, test, test_ids, groups, device):
    pred = np.full(len(test[1]), -1, dtype=np.int64)
    for j, model in enumerate(models):
        model.eval()
        rows = test_ids[groups == j]
        for start in range(0, len(rows), 256):
            batch = rows[start:start+256]
            x, _ = exp4_batch(test, batch, device)
            pred[batch] = model(x).argmax(1).cpu().numpy()
    if (pred < 0).any():
        raise ValueError("测试集存在未预测样本")
    return pred, int((pred == test[1].numpy()).sum())

def exp4_fit(folder, method, train, test, split, cfg, identity):
    path = folder / method
    path.mkdir(exist_ok=True)
    checkpoint = path / "checkpoint.pt"
    device = cfg["device"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg["seed"])
        models = [exp4_cnn(cfg["hidden"]).to(device) for _ in range(1 if method == "Global" else 4)]
        worker = exp4_cnn(cfg["hidden"]).to(device)
    # 纯 SGD 无动量，客户端之间没有优化器状态。每轮的批次随机数由轮号和设备号确定。
    optimizer = torch.optim.SGD(worker.parameters(), lr=cfg["lr"])
    history, elapsed = [], 0.0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(f"断点与当前实验不符 {checkpoint}")
        for model, state in zip(models, saved["models"], strict=True):
            model.load_state_dict(state)
        history, elapsed = saved["history"], saved["seconds"]

    start = perf_counter()
    ids = split["train_ids"]
    with tqdm(total=len(ids) * cfg["rounds"], initial=len(ids) * len(history),
              desc=method, unit="client", leave=False) as bar:
        for step in range(len(history) + 1, cfg["rounds"] + 1):
            bar.set_description(f"{method} {step}/{cfg['rounds']} 分组")
            groups = exp4_groups(method, models, train, split, device)
            bar.set_description(f"{method} {step}/{cfg['rounds']} 训练")
            row = exp4_round(models, worker, optimizer, train, ids, groups, step, cfg, bar)
            history.append(row)
            print(f"{method} round {step}/{cfg['rounds']}: train batch loss={row['train_batch_loss']:.6f}, active={row['active']}", flush=True)
            bar.set_postfix(active=row["active"])
            temp = checkpoint.with_suffix(".tmp")
            torch.save(dict(identity=identity, history=history, seconds=elapsed + perf_counter() - start,
                            models=[m.state_dict() for m in models]), temp)
            temp.replace(checkpoint)
            (path / "history.json").write_text(json.dumps(history, indent=2))

    groups = exp4_groups(method, models, train, split, device, testing=True)
    pred, correct = exp4_evaluate(models, test, split["test_ids"], groups, device)
    np.savez_compressed(path / "predictions.npz", pred=pred, target=test[1].numpy(), test_group=groups)
    (path / "history.json").write_text(json.dumps(history, indent=2))
    return dict(accuracy=100 * correct / len(pred), correct=correct, n_test=len(pred),
                active=history[-1]["active"], rounds=len(history), seconds=elapsed + perf_counter() - start,
                status="completed", stop="fixed_rounds")

def exp4_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def exp4_directory(cfg, resume):
    inputs = [EXP4_RAW / f"{s}-{t}" for s in ("train", "t10k")
              for t in ("images-idx3-ubyte", "labels-idx1-ubyte")]
    funcs = [exp4_mnist, exp4_partition, exp4_cluster, exp4_cnn, exp4_batch, exp4_select,
             exp4_groups, exp4_round, exp4_evaluate, exp4_fit, exp4_hash, exp4_directory, run_experiment4]
    code = "\n".join(inspect.getsource(f) for f in funcs)
    config = dict(cfg, methods=EXP4_METHODS, rotations=[0, 90, 180, 270], global_k=4,
                  torch=str(torch.__version__), numpy=np.__version__, sklearn=sklearn.__version__,
                  sha256={p.name: exp4_hash(p) for p in inputs + [exp4_source]},
                  code_sha256=hashlib.sha256(code.encode()).hexdigest())
    payload = json.dumps(config, indent=2, sort_keys=True)
    if resume is not None:
        out = EXP4_RESULTS / resume
        if not out.name.startswith("experiment4_personalization_") or out.parent != EXP4_RESULTS:
            raise ValueError("请提供实验四批次目录名")
        if (out / "config.json").read_text() != payload:
            raise ValueError("请检查批次、配置、数据及源码")
        if (out / "Table2.csv").exists():
            raise ValueError("该批次已完成，新实验请使用 resume=None")
    else:
        EXP4_RESULTS.mkdir(exist_ok=True, parents=True)
        for index in range(1, 1000000):
            out = EXP4_RESULTS / f"experiment4_personalization_{index:03d}"
            try:
                out.mkdir()
                break
            except FileExistsError:
                continue
        (out / "config.json").write_text(payload)
        (out / "source.txt").write_text(code)
    return out, exp4_hash(out / "config.json")

def run_experiment4(cfg, resume=None):
    if min(cfg["rounds"], cfg["local_steps"], cfg["batch_size"], cfg["lr"]) <= 0:
        raise ValueError("轮数、更新步数、批大小和学习率必须为正")
    out, digest = exp4_directory(cfg, resume)
    print(out, cfg["device"])
    trials = out / "trials.csv"
    rows = [dict(devices=d, local_k=q, method=m, status="pending", stop="not_started")
            for d, q in cfg["settings"] for m in EXP4_METHODS]
    if trials.exists():
        saved = pd.read_csv(trials)
        keys = ["devices", "local_k", "method"]
        if not saved[keys].equals(pd.DataFrame(rows)[keys]):
            raise ValueError("试验清单与当前参数不符")
        rows = saved.to_dict("records")

    def save():
        temp = trials.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(temp, index=False)
        temp.replace(trials)

    save()
    train, test = exp4_mnist("train"), exp4_mnist("t10k")
    with tqdm(total=len(rows), desc="Table 2", unit="run") as progress:
        for d, q in cfg["settings"]:
            folder = out / f"devices{d}_k{q}"
            folder.mkdir(exist_ok=True)
            file = folder / "split.npz"
            split = None
            for row in rows:
                if (row["devices"], row["local_k"]) != (d, q):
                    continue
                method = row["method"]
                progress.set_postfix(devices=d, local_k=q, method=method)
                if row["status"] == "completed":
                    progress.update(1)
                    continue
                start = perf_counter()
                row.update(status="running", stop="", seconds=0)
                save()
                try:
                    if split is None:
                        if not file.exists():
                            angles, tr, te = exp4_partition(train, test, d, q, cfg["seed"])
                            routes = exp4_cluster(train[0], test[0], tr, te, q, cfg["seed"])
                            temp = folder / "split.tmp.npz"
                            np.savez_compressed(temp, angles=90 * angles, train_ids=tr, test_ids=te, **routes)
                            temp.replace(file)
                        with np.load(file) as data:
                            split = {k: data[k] for k in ("train_ids", "test_ids", "train_group", "test_group")}
                        split_hash = exp4_hash(file)
                        if any(r.get("split_sha256") != split_hash for r in rows
                               if (r["devices"], r["local_k"]) == (d, q) and r["status"] == "completed"):
                            raise ValueError("客户端划分与已完成的方法不符")
                    row["split_sha256"] = split_hash
                    identity = (digest, split_hash, d, q, method)
                    row.update(exp4_fit(folder, method, train, test, split, cfg, identity))
                except (Exception, KeyboardInterrupt) as exc:
                    row.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                               stop=repr(exc), seconds=perf_counter() - start)
                    raise
                finally:
                    save()
                progress.update(1)
                tqdm.write(f"{d} devices, k'={q}, {method}  {row['accuracy']:.2f}%")

    table = pd.DataFrame(rows).pivot(index=["devices", "local_k"], columns="method", values="accuracy")
    table = table.reindex(index=[tuple(pair) for pair in cfg["settings"]], columns=EXP4_METHODS)
    temp = out / "Table2.tmp"
    table.to_csv(temp)
    temp.replace(out / "Table2.csv")
    return out, table


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Matched longer-round diagnostic for Table 2")
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--settings", choices=["first","all"], default="first")
    p.add_argument("--resume")
    p.add_argument("--device", choices=["mps","cpu"], default="mps")
    a = p.parse_args()
    if a.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; no CPU fallback without explicit --device cpu")
    cfg = dict(EXP4, rounds=a.rounds, device=a.device,
               settings=EXP4["settings"][:1] if a.settings == "first" else EXP4["settings"])
    print("Fixed training budget:", cfg, flush=True)
    run_experiment4(cfg, resume=a.resume)
