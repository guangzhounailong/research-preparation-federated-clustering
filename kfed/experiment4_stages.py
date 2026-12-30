"""Table 2 staged study. Only export the final table. Run from Code/."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.spatial.distance import cdist
import experiment4_rounds_pilot as base

ROOT = base.EXP4_RESULTS
DATA = ROOT / "experiment4_personalization_001"
DEVICE = base.EXP4["device"]
SEED = 66


def checked(path, sha):
    if base.exp4_hash(path) != sha:
        raise ValueError(f"Input changed: {path}")


def inputs():
    cfg = json.loads((DATA / "config.json").read_text())
    for name, sha in cfg["sha256"].items():
        checked(base.exp4_source if name == "algorithms.py" else base.EXP4_RAW / name, sha)
    assert cfg["seed"] == SEED and cfg["local_steps"] == 10 and cfg["batch_size"] == 50
    return base.exp4_mnist("train"), base.exp4_mnist("t10k")


def partition(d, q):
    file = DATA / f"devices{d}_k{q}" / "split.npz"
    trials = pd.read_csv(DATA / "trials.csv")
    sha, = trials.query("devices==@d and local_k==@q").split_sha256.unique()
    checked(file, sha)
    with np.load(file) as z:
        return dict(z)


def load_prefix(d, q, method, models, split):
    # Use only verified baseline rounds with the same schedule and split.
    folder = ROOT / "experiment4_personalization_002" if method == "Global" else DATA
    config = json.loads((folder / "config.json").read_text())
    assert all(config[k] == v for k,v in dict(lr=.01, seed=66, batch_size=50,
                                              hidden=200, local_steps=10, device=DEVICE).items())
    checked(folder / "source.txt", config["code_sha256"])
    sub = folder / f"devices{d}_k{q}"
    state = torch.load(sub / method / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert tuple(state["identity"]) == (base.exp4_hash(folder / "config.json"),
                                        base.exp4_hash(sub / "split.npz"), d, q, method)
    with np.load(sub / "split.npz") as z:
        assert all(np.array_equal(z[k], split[k]) for k in split)
    for model, weights in zip(models, state["models"], strict=True):
        model.load_state_dict(weights)
    return len(state["history"])


@torch.no_grad()
def measure(models, data, ids, groups):
    correct, loss = 0, 0.
    for j, model in enumerate(models):
        rows = ids[groups == j]
        for start in range(0, len(rows), 256):
            idx = rows[start:start+256]
            x, y = data[0][idx], data[1][idx]
            logits = model(x)
            correct += (logits.argmax(1) == y).sum()
            loss += nn.functional.cross_entropy(logits, y, reduction="sum")
    return float(loss) / ids.size, float(correct) * 100 / ids.size


def tensors(data, norm):
    x = data[0].to(DEVICE, dtype=torch.float32).div_(255)
    if norm:
        x.sub_(.1307).div_(.3081)
    return x, data[1].to(DEVICE)


def train_one(name, split, data, method, rounds, lr=.01, momentum=0., warm=False,
              select=None, groups=None, test=None, test_groups=None, cache=None):
    torch.manual_seed(SEED)
    models = [base.exp4_cnn(200).to(DEVICE) for _ in range(1 if method == "Global" else 4)]
    worker = base.exp4_cnn(200).to(DEVICE)
    opt = torch.optim.SGD(worker.parameters(), lr=lr, momentum=momentum)
    ids = split["train_ids"]
    if groups is None:
        groups = np.zeros_like(ids) if method == "Global" else split["train_group"]
    start = load_prefix(100, 1, method, models, split) if warm else 0
    print(name, method, "start", start, rounds, DEVICE, flush=True)
    if cache is not None and cache.exists():
        state = torch.load(cache, map_location="cpu", weights_only=True)
        assert state["job"] == (name, method, rounds, lr, momentum)
        for model, weights in zip(models, state["models"], strict=True):
            model.load_state_dict(weights)
        start = state["step"]
        score = state["score"]
    clock = perf_counter()
    for step in range(start+1, rounds+1):
        if select:
            groups = select(models, data, ids, step)
        totals = [[torch.zeros_like(p) for p in m.parameters()] for m in models]
        counts = [0]*len(models)
        for i,(rows,labels) in enumerate(zip(ids,groups)):
            rng = np.random.default_rng([SEED,step,i])
            for j in np.unique(labels):
                subset = rows[labels == j]
                worker.load_state_dict(models[j].state_dict())
                opt.state.clear()
                idx = rng.choice(subset, (10,50), replace=True)
                xb,yb = data[0][idx],data[1][idx]
                for x,y in zip(xb.unbind(), yb.unbind()):
                    opt.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(worker(x), y)
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    for total,p in zip(totals[j],worker.parameters()):
                        total.add_(p, alpha=len(subset))
                counts[j] += len(subset)
        assert sum(counts)==ids.size
        with torch.no_grad():
            for model,total,n in zip(models,totals,counts):
                if n:
                    for p,acc in zip(model.parameters(),total):
                        p.copy_(acc.div_(n))
        if step%10==0 or step==rounds or step==start+1:
            score = measure(models,data,ids[:,:4000//len(ids)],groups[:,:4000//len(ids)])
            if not np.isfinite(score[0]):
                raise FloatingPointError(name)
            print(name,method,step,round(perf_counter()-clock,1),counts,"train CE/ACC",score,flush=True)
            if cache is not None:
                tmp = cache.with_suffix(".part")
                torch.save(dict(job=(name,method,rounds,lr,momentum), step=step, score=score,
                                models=[m.state_dict() for m in models]), tmp)
                tmp.replace(cache)
    if test is None:
        return score
    if select:
        chosen = select(models, data, ids, rounds+1)
        test_groups = np.broadcast_to(chosen[:, :1],split["test_ids"].shape)
    elif method == "Global":
        test_groups = np.zeros_like(split["test_ids"])
    assert test_groups.shape == split["test_ids"].shape
    assert test_groups.min() >= 0 and test_groups.max() < len(models)
    return measure(models,test,split["test_ids"],test_groups)[1]


def stage1():
    data = tensors(inputs()[0], False)
    s = partition(100,1)
    for method in ["Global","k-FED"]:
        train_one("rounds",s,data,method,100,warm=True)


# One change per row. Select on the fixed training probe only.
OPTIONS = [(False, .01, 0.), (True, .01, 0.), (True, .01, .9), (True, .03, .9)]


def stage2():
    s = partition(100, 1)
    raw = inputs()[0]
    losses = []
    for i,(norm,lr,mu) in enumerate(OPTIONS):
        score = train_one(f"pilot {i+1}/4",s,tensors(raw,norm),"Global",10,lr,mu)
        losses.append(score[0])
    best = int(np.argmin(losses))
    print("Training CE", losses, "selected", best, OPTIONS[best],flush=True)
    return best


@torch.no_grad()
def choose(models, data, ids, step):
    # Vectorize over client boundaries while scoring every training image.
    rows = ids.ravel()
    losses = []
    for model in models:
        chunks = []
        for start in range(0, rows.size, 512):
            j = rows[start:start+512]
            chunks.append(nn.functional.cross_entropy(model(data[0][j]),data[1][j],reduction="none"))
        losses.append(torch.cat(chunks).view(ids.shape).mean(1))
    scores = torch.stack(losses)
    if not torch.isfinite(scores).all():
        raise FloatingPointError(step)
    return np.broadcast_to(scores.argmin(0).cpu().numpy()[:,None], ids.shape)


def route(s, raw, method):
    def group(key, images):
        ids = s[key+"_ids"]
        if method == "Oracle":
            # Rotation labels are used only for this diagnostic.
            return ids // (len(images)//4)
        if method == "Nearest":
            x = images.numpy().reshape(len(images),784)
            return np.stack([cdist(x[idx].astype(np.float32)/255,s["centers"]).argmin(1) for idx in ids])
        return s[key+"_group"]
    return [group(key, data[0]) for key,data in zip(("train","test"), raw)]


def final(option, rounds, work):
    norm, lr, mu = OPTIONS[option]
    raw = inputs()
    train, test = [tensors(data,norm) for data in raw]
    methods = ["Global","IFCA","k-FED","Nearest","Oracle"]
    rows = []
    job = 0
    work.mkdir(parents=True,exist_ok=True)
    # A transient manifest prevents reusing a checkpoint after changing the recipe.
    files = [Path(__file__), Path(base.__file__), DATA/"config.json", DATA/"trials.csv"]
    manifest = json.dumps([option,rounds,DEVICE,torch.__version__,[base.exp4_hash(p) for p in files]])
    identity = work/"identity"
    if identity.exists() and identity.read_text() != manifest:
        raise ValueError("Different experiment in scratch directory")
    identity.write_text(manifest)
    ledger = work/"finished.json"
    done = json.loads(ledger.read_text()) if ledger.exists() else {}
    for d,q in [(100,1),(200,1),(100,2),(200,2)]:
        s = partition(d,q)
        for key,size in [("train",240000),("test",40000)]:
            assert np.array_equal(np.sort(s[key+"_ids"].ravel()),np.arange(size))
        row = dict(devices=d,local_k=q,rounds=rounds,seed=SEED,normalize=norm,lr=lr,momentum=mu)
        for method in methods[:3 if q==1 else 5]:
            job += 1
            name = f"{job}/16 D{d} K{q}"
            key = name+method
            cache = work/f"job{job}.pt"
            if key not in done:
                start = perf_counter()
                groups,tg = route(s,raw,method)
                score = train_one(name,s,train,method,rounds,lr,mu,select=choose if method=="IFCA" else None,
                                  groups=None if method=="Global" else groups,test=test,test_groups=tg,cache=cache)
                done[key] = score
                tmp = work/"finished.tmp"
                tmp.write_text(json.dumps(done))
                tmp.replace(ledger)
                print("Completed",key,score,round(perf_counter()-start,1),"seconds",flush=True)
            row[method] = done[key]
        rows.append(row)
    result = pd.DataFrame(rows)
    assert len(done)==16 and result[methods].count().tolist()==[4,4,4,2,2]
    for n in range(1,100000):
        out = ROOT/f"experiment4_final_{n:03d}"
        try:
            out.mkdir()
            break
        except FileExistsError:
            continue
    result.to_csv(out/"Table2.csv",index=False)
    pd.testing.assert_frame_equal(result,pd.read_csv(out/"Table2.csv"))
    print(out, result.to_string(index=False), sep="\n", flush=True)
    # Delete only transient files created for this experiment after verifying export.
    for j in range(1,17):
        (work/f"job{j}.pt").unlink(missing_ok=True)
    ledger.unlink()
    identity.unlink()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["rounds","pilot","final","all"], default="all", nargs="?")
    p.add_argument("--option", type=int, choices=range(len(OPTIONS)))
    p.add_argument("--rounds",type=int,default=100)
    p.add_argument("--scratch",type=Path)
    args = p.parse_args()
    if args.stage in ("rounds","all"):
        stage1()
    if args.stage in ("pilot","all"):
        args.option = stage2()
    if args.stage in ("final","all"):
        import tempfile
        if args.option is None or args.rounds < 1:
            p.error("Specify --option and positive rounds")
        final(args.option,args.rounds,args.scratch or Path(tempfile.mkdtemp(prefix="kfed4-")))
