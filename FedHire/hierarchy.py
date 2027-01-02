"""Figure 2. Fit one hierarchy per seed, then refit weighted K-modes on column subsets."""
from copy import deepcopy
import csv
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

import author_methods as am


def subsets(depth):
    for i in range(depth):
        yield "accumulate", i + 1, list(range(i + 1))
        yield "remove", i + 1, [j for j in range(depth) if j != i]


def evaluate(ds, rows, cfg, seed, status):
    order = np.concatenate(rows)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(ds["y"])))
    clients = [ds["X"][idx].astype(np.float32) for idx in rows]
    k = ds["k_star"]
    points, proto, local_k = am._local_prototypes(clients, k, cfg, status, True)
    encoded, rng, info = am._encode_mhr(points, k, cfg, seed, status)
    depth = encoded.shape[1]
    limits = am.mc.limits.copy()

    def fit(columns, label):
        am.mc.limits[:] = limits
        codes = encoded[:, columns]
        unique = len(np.unique(codes, axis=0)) if columns else 0
        result = dict(kept=[i+1 for i in columns], unique_codes=unique)
        if unique < k:
            return dict(result, status="unavailable", error="empty subset" if not columns else "unique codes < K")
        # Restore the same post-MHR random state for every fit, including Full.
        pred, zero, starts = am._multi_start(codes, k, deepcopy(rng), cfg["kmodes_n_init"],
                                             lambda msg: status(f"{label} {msg}"))
        aligned = np.empty(len(order), dtype=int)
        aligned[order] = am._fix_zero_matches(points, pred, zero)[proto]
        return dict(result, status="ok", purity=float(am.purity(ds["y"], aligned)),
                    k_actual=len(np.unique(aligned)), zero_samples=int(zero[proto].sum()),
                    iteration_limits=am.mc.limits.copy(), kmodes_selected=starts["kmodes_selected"],
                    kmodes_limit_starts=starts["kmodes_limit_starts"])

    full = fit(list(range(depth)), "Full")
    common = dict(depth=depth, local_k=local_k, n_prototypes=len(points), layers=info["layers"],
                  mhr_retries=info["mhr_retries"], full_purity=full["purity"])
    yield dict(common, mode="full", layer=0, **full)
    for mode, layer, columns in subsets(depth):
        result = full if len(columns) == depth else fit(columns, f"{mode} {layer}/{depth}")
        yield dict(common, mode=mode, layer=layer, **result)


def run(project, datasets, splits, cfg):
    root = project / "results"
    prefix = "experiment3_fig2_"
    nums = [int(p.name[len(prefix):]) for p in root.glob(prefix+"*") if p.name[len(prefix):].isdigit()]
    folder = root / f"{prefix}{max(nums, default=0)+1:03d}"
    folder.mkdir(parents=True, exist_ok=False)
    print(folder)
    fields = ["dataset","seed","mode","layer","status","error","purity","full_purity",
              "depth","layers","kept","unique_codes","k_star","k_actual","local_k","n_prototypes",
              "zero_samples","iteration_limits","mhr_retries","kmodes_selected","kmodes_limit_starts",
              "elapsed_seed_s", *cfg]
    with (folder/"trials.csv").open("x", newline="") as log, threadpool_limits(1), tqdm(
            total=len(datasets)*cfg["n_runs"], unit="hierarchy") as bar:
        writer = csv.DictWriter(log, fieldnames=fields)
        writer.writeheader()
        for name, ds in datasets.items():
            for seed in range(cfg["n_runs"]):
                bar.set_description(f"{name} seed={seed}", refresh=False)
                start = last = perf_counter()
                def status(msg):
                    nonlocal last
                    if perf_counter()-last > .4:
                        bar.set_postfix_str(msg)
                        last = perf_counter()
                base = dict(cfg, dataset=name, seed=seed, k_star=ds["k_star"])
                try:
                    for row in evaluate(ds, splits[name][0], cfg, seed, status):
                        writer.writerow(dict(base, **row, elapsed_seed_s=perf_counter()-start))
                        log.flush()
                except Exception as exc:
                    writer.writerow(dict(base, status="failed", error=repr(exc), elapsed_seed_s=perf_counter()-start))
                    raise
                bar.update()
    return folder


def summarize(folder, names, n_runs):
    data = pd.read_csv(folder/"trials.csv")
    keys = ["dataset","seed"]
    full = data[data["mode"]=="full"].set_index(keys)
    expected = pd.MultiIndex.from_product([list(names),range(n_runs)])
    if (len(full)!=len(expected) or len(expected.difference(full.index))
            or not full.status.eq("ok").all() or not data.status.isin(["ok","unavailable"]).all()):
        raise ValueError(f"运行不完整，请检查 {folder}/trials.csv")
    for key, group in data.groupby(keys):
        ref = full.loc[key]
        depth = int(ref.depth)
        pairs = set(zip(group["mode"], group.layer))
        if (len(group)!=1+2*depth or pairs!={("full",0)} | {(m,i) for m,i,_ in subsets(depth)}
                or not group.full_purity.eq(ref.purity).all()
                or not group.loc[group.status=="ok","purity"].between(0,1).all()
                or not group.loc[(group["mode"]=="accumulate") & (group.layer==depth),"purity"].eq(ref.purity).all()):
            raise ValueError(f"层记录异常 {key}")
    tests = data[data["mode"]!="full"].copy()
    tests["paired_full"] = tests.full_purity.where(tests.status=="ok")
    tests["drop"] = tests.paired_full-tests.purity
    summary = tests.groupby(["dataset","mode","layer"],sort=False).agg(
        available_seeds=("seed","size"), n=("purity","count"), purity=("purity","mean"),
        paired_full=("paired_full","mean"), mean_drop=("drop","mean")).reset_index()
    summary.to_csv(folder/"summary.csv",index=False)
    return summary, full.groupby(level=0,sort=False).purity.mean()


def plot(summary, full):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), layout="constrained")
    for letter, ax, (name, ref) in zip("abcd", axes.flat, full.items()):
        group = summary[summary.dataset==name]
        x = np.arange(1, int(group.layer.max())+1)
        labels = []
        for mode, shift, color, title in [
                ("accumulate", -.2, "#3274ad", "Accumulation Performance"),
                ("remove", .2, "#dc514b", "Importance Evaluation")]:
            sub = group[group["mode"]==mode].set_index("layer").reindex(x)
            ax.bar(x+shift, sub.purity, width=.38, color=color, label=title)
            labels.append(sub.n.to_numpy())
        ax.axhline(ref, color="#555555", ls="--", lw=1.2, label="Fed-HIRE (Full)")
        ticks = [f"{i}\n{a}" if a==b else f"{i}\n{a}/{b}" for i,a,b in zip(x,*labels)]
        ax.set_xticks(x,ticks,fontsize=8)
        ax.set_xlabel("Hierarchy level (second row: valid seeds, blue/red when different)")
        ax.set_ylabel("Purity")
        ax.set_title(f"({letter}) Dataset: {name}", fontweight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.3)
        ax.set_ylim(0, min(1.1,max(ref,group.purity.max())*1.27))
        ax.legend(loc="upper center",ncol=3,fontsize=8)
    return fig
