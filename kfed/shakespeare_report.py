"""Publish the Shakespeare-only 500-round comparison and its extra selection ablation."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shakespeare_selection import ROOT, METHODS, AUTHOR, FILES, digest

EXTRA = 'pow-d+k-FED (5-round cooldown)'


def read_run(work, methods):
    cfg = json.loads((work/'manifest.json').read_text())
    for file in [AUTHOR, *FILES]:
        if cfg['files'][file.name] != digest(file):
            raise ValueError(f'Data or author code mismatch: {file.name}')
    df = pd.read_csv(work/'curves.csv')
    full = json.loads((work/'full.json').read_text())
    if set(df.method) != set(methods) or set(full) != set(methods):
        raise ValueError("Incomplete experiment")
    for m, part in df.groupby('method'):
        if not np.array_equal(part['round'].values, np.arange(1,501)):
            raise ValueError(f"Missing or duplicate rounds: {m}")
    df['full_train_loss_at_500'] = df.method.map(full)
    if not np.isfinite(df.select_dtypes('number')).all().all() or not (df.dataset == 'Shakespeare').all():
        raise ValueError("Invalid Shakespeare record")
    return cfg,df


def plot(df, path):
    styles = [('#088ba7','--'),('#e07418','-.'),('#bd1372','-'),('#5251a5',':')]
    fig,axes = plt.subplots(1,2,figsize=(10,4.3),gridspec_kw={'width_ratios':[1.35,1]},layout='constrained')
    for ax in axes:
        zoom = ax is axes[1]
        for method,(color,style) in zip(METHODS+[EXTRA],styles):
            if not zoom and method==EXTRA:
                continue
            rows=df[df.method==method]
            y=rows.training_loss.rolling(20).mean() if zoom else rows.training_loss
            ax.plot(rows['round'],y,color=color,linestyle=style,lw=1.7 if zoom else 1.25,label=method)
        ax.set_xlim((350,500) if zoom else (0,500))
        if zoom:
            subset=df[df['round']>=330].training_loss
            ax.set_ylim(subset.min()-.03,subset.max()+.14)
        ax.set_xlabel('# Rounds')
        ax.set_ylabel('Training Loss')
        ax.set_title('Last 150 rounds · 20-round mean' if zoom else 'Shakespeare · Figure 4')
        ax.grid(axis='y',alpha=.16)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(loc='upper right',frameon=False,fontsize=8)
    fig.savefig(path,dpi=240)
    plt.close(fig)


def publish(main, extra):
    cfg,df=read_run(main,METHODS)
    other,ablation=read_run(extra,[METHODS[-1]])
    for key in set(cfg)|set(other):
        if key not in {'files','method','cooldown'} and cfg.get(key)!=other.get(key):
            raise ValueError(f'Different {key}')
    assert other['cooldown']==5 and cfg.get('cooldown',0)==0
    assert np.array_equal(df[df.method==METHODS[-1]].pool_clusters,ablation.pool_clusters)
    ablation['method']=EXTRA
    table=pd.concat([df,ablation],ignore_index=True)
    for i in range(1,100000):
        out=ROOT/'results'/f'experiment5_shakespeare_{i:03d}'
        try:
            out.mkdir()
            break
        except FileExistsError:
            continue
    table.to_csv(out/'Figure4_Shakespeare.csv',index=False)
    pd.testing.assert_frame_equal(table,pd.read_csv(out/'Figure4_Shakespeare.csv'))
    plot(table,out/'Figure4_Shakespeare.png')
    print(out)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('main',type=Path)
    cli.add_argument('extra',type=Path)
    args=cli.parse_args()
    publish(args.main,args.extra)
