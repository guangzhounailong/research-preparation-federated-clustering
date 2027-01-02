"""Fed-HIRE Fig. 3. Sequential CPU wall time, excluding data preparation."""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm
import author_methods as am


def competition(x, centers, beta, count, budget=64 << 20):
    """Compute winners in row order. No parameter updates between blocks."""
    k, d = centers.shape
    # The authors' broadcast subtract and square can coexist, both float64.
    step = max(1, budget // (16 * k * d))
    labels = np.empty(len(x), dtype=int)
    penalty = np.zeros(k)
    for i in range(0, len(x), step):
        block = x[i:i+step]
        scores = am.mc._score_matrix(block, centers, beta, count)
        labels[i:i+step] = scores.argmax(axis=1)
        if k > 1:
            rows = np.arange(len(block))
            a, b = np.argpartition(-scores, kth=1, axis=1)[:, :2].T
            runner = np.where(scores[rows,a] >= scores[rows,b], b, a)
            np.add.at(penalty, runner, scores[rows,runner])
    return labels, penalty


def timing_adapter():
    # Isolate changes from the notebook's experiments 1–3.
    adapter = am._load(Path(am.__file__))
    src = adapter._mc_source
    start = src.index("        score = _score_matrix(X, C, belta, cnt)")
    end = src.index("        if np.array_equal(new_y, y):", start)
    src = src[:start] + """        new_y, penalty = competition(X, C, belta, cnt)
        wins = np.bincount(new_y, minlength=k).astype(float)
        belta += rate * wins
        cnt += wins
        belta -= rate * penalty
""" + src[end:]
    adapter.mc = am._load(adapter.HIRE / "MultiClustering.py", src,
                          limits=[], competition=competition)
    return adapter


def synthetic(n, d, seed):
    """Local model: ten balanced Gaussian classes with three subcenters each."""
    rng = np.random.default_rng(seed)
    means = rng.uniform(-5, 5, (10, d)).astype(np.float32)
    centers = np.repeat(means, 3, axis=0)
    centers += rng.standard_normal(centers.shape, dtype=np.float32)
    ids = rng.permutation(np.arange(n) % 30)
    x = rng.standard_normal((n, d), dtype=np.float32)
    for i in range(30):
        x[ids == i] += centers[i]
    return MinMaxScaler(copy=False).fit_transform(x)


def plan(sizes, seeds):
    rows = [(axis, size, size if axis=="SN" else 1000, 20 if axis=="SN" else size,
             method, seed) for axis in ("SN","SD") for size in sizes
            for method in am.METHODS for seed in seeds]
    grid = pd.DataFrame(rows, columns=["axis","size","n","d","method","seed"])
    if grid.empty or grid.duplicated().any() or min(sizes) < 30:
        raise ValueError("检查规模和种子，不能重复或为空")
    return grid


def run(project, split_clients, cfg, sizes, seeds, resume=None):
    grid = plan(sizes, seeds)
    adapter = timing_adapter()
    root = project / "results"
    prefix = "experiment4_fig3_"
    dirs = [p for p in root.glob(prefix+"*") if p.name[len(prefix):].isdigit()]
    if resume is None:
        number = max((int(p.name[len(prefix):]) for p in dirs), default=0)+1
        folder = root / f"{prefix}{number:03d}"
        folder.mkdir(parents=True, exist_ok=False)
        grid.assign(**cfg).to_csv(folder/"plan.csv", index=False)
    else:
        folder = root / resume
        if folder not in dirs:
            raise ValueError("只能继续已有的实验四目录")
        pd.testing.assert_frame_equal(pd.read_csv(folder/"plan.csv"), grid.assign(**cfg))
    print(folder, flush=True)
    log = folder/"trials.csv"
    keys = list(grid.columns)
    done = set()
    if log.exists():
        previous = pd.read_csv(log)
        done = set(previous.loc[previous.status=="ok",keys].itertuples(index=False,name=None))
    fields = keys + ["status","seconds","client_sizes","local_k","n_prototypes",
                     "k_star","k_actual","layers","iteration_limits","mhr_retries","error"]
    with log.open("a", newline="") as stream, threadpool_limits(1), tqdm(
            total=len(grid), initial=len(done), unit="trial") as bar:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if stream.tell()==0:
            writer.writeheader()
            stream.flush()
        last = perf_counter()
        def status(message):
            nonlocal last
            if perf_counter()-last > .5:
                bar.set_postfix_str(message)
                last = perf_counter()

        for (axis,size), block in grid.groupby(["axis","size"], sort=False):
            pending = [key for key in block.itertuples(index=False,name=None) if key not in done]
            if not pending:
                continue
            _,_,n,d,_,_ = pending[0]
            bar.set_description(f"{axis} {size} / split")
            x = synthetic(n,d,cfg["split_seed"])
            indices,_ = split_clients(x,cfg)
            np.testing.assert_array_equal(np.sort(np.concatenate(indices)),np.arange(n))
            clients = [x[idx] for idx in indices]
            del x
            for key in pending:
                method,seed = key[-2:]
                bar.set_description(f"{axis} {size} / {method} / seed {seed}")
                row = dict(zip(keys,key), k_star=10, client_sizes=list(map(len,clients)))
                # Keep inputs identical even for upstream methods with in-place operations.
                data = [a.copy() for a in clients]
                start = perf_counter()
                try:
                    pred,info = adapter.predict(method,data,10,cfg,seed,status)
                    row["seconds"] = perf_counter()-start
                    if pred.shape != (n,) or not np.isfinite(pred).all():
                        raise ValueError("Invalid predictions")
                    row.update(status="ok", k_actual=len(np.unique(pred)))
                    row.update({k:v for k,v in info.items() if k in fields})
                    del pred,info
                except Exception as exc:
                    row.update(status="failed", seconds=perf_counter()-start, error=repr(exc))
                    bar.write(f"{key}: {exc!r}")
                finally:
                    del data
                writer.writerow(row)
                stream.flush()
                bar.update()
            del clients
    return folder


def report(folder):
    grid = pd.read_csv(folder/"plan.csv")
    keys = ["axis","size","n","d","method","seed"]
    trials = pd.read_csv(folder/"trials.csv").drop_duplicates(keys,keep="last")
    data = grid[keys].merge(trials,on=keys,how="left",validate="one_to_one")
    bad = data.status.ne("ok") | ~data.seconds.gt(0)
    if bad.any():
        print(data.loc[bad,keys+["error"]].head(10).to_string(index=False))
        raise RuntimeError(f"{bad.sum()} 条缺失或失败，请在 4.2 用 resume='{folder.name}' 继续")
    result = data.groupby(keys[:-1],sort=False).seconds.agg(["size","mean","std"]).rename(
        columns={"size":"runs","mean":"mean_s","std":"std_s"}).reset_index()
    result.to_csv(folder/"summary.csv",index=False)
    return result


def plot(result):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    fig,axes = plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for ax,axis,title in zip(axes,("SN","SD"),("The Number of Total Objects $n$",
                                              "The Number of Dimensions $d$")):
        for method,color,marker in zip(am.METHODS,["#1f77b4","#2ca02c","#ff7f0e","#9467bd","#d62728"],"os^d<"):
            sub = result[(result.axis==axis)&(result.method==method)].sort_values("size")
            ax.plot(sub["size"],sub.mean_s,"--",marker=marker,color=color,label=method,lw=1.4,ms=5)
        ax.set(xlabel=title,ylabel="Time (s)",xlim=(0,None),ylim=(0,None))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v/1000:g}k" if v>=1000 else f"{v:g}"))
        ax.grid(alpha=.4)
        ax.legend(loc="upper left",fontsize=9)
    return fig
