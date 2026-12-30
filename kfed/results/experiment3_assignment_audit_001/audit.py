from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
base=out.parent/'experiment3_communication_001'
cfg=json.loads((base/'config.json').read_text())
ref=base.parent/cfg['oracle_dir']
c2=json.loads((ref/'config.json').read_text())
book=json.loads(Path("kfed/replication.ipynb").read_text())
for cell in book['cells']:
    if cell['id'] in ['heterogeneity-00','heterogeneity-01','heterogeneity-02','communication-00','communication-01']:
        exec(''.join(cell['source']))
assert EXP2_SHA==cfg['author_sha256']
allrows=pd.read_csv(base/'trials.csv')
k=cfg["k"]
Z=cfg["devices"]
seed=cfg['seed']

def hungarian_agreement(y,p):
    counts=np.zeros((k,k),dtype=int)
    np.add.at(counts,(y,p),1)
    r,c=linear_sum_assignment(counts,maximize=True)
    return counts[r,c].sum()/len(y)*100

def audit(name):
    X,ids,oracle=exp3_inputs(name,ref,c2)
    orig=allrows.loc[allrows.dataset==name]
    b=orig[orig.method=='distributed']
    basecost=b.cost.iloc[-1]
    assert b.nonempty_k.eq(k).all() and b.cost.is_monotonic_decreasing
    f=np.load(base/f"{name}_distributed.npz")
    np.testing.assert_array_equal(f['ids'],ids)
    assert np.isclose(exp2_cost(X,f['pred']),basecost)
    print(name,'distributed last',basecost, 'per sample',basecost/len(X),flush=True)
    rows=[]
    for row in orig[orig.method=='k-FED'].itertuples():
        q=row.partition_k
        f=np.load(base/f"{name}_k{q}.npz")
        assert np.array_equal(f['ids'],ids)
        parts=exp2_structured(oracle,Z,q,k,np.random.default_rng([seed,q]))
        assert np.array_equal(np.sort(np.concatenate(parts)),np.arange(len(X)))
        assert all(np.all(f['device'][idx]==z) for z,idx in enumerate(parts))
        np.random.seed(seed)
        loc,cen=exp2_author.kfed([X[idx] for idx in parts],dev_k=q,k=k)
        map_centers=exp2_author.get_clustering(loc,cen)
        block=np.empty(len(X),int)
        sizes=np.zeros((Z,k),int)
        np.add.at(sizes,(f['device'],oracle),1)
        for z,idx in enumerate(parts):
            block[idx]=z*q+exp2_author.get_clustering(X[idx],loc[z*q:(z+1)*q])
        pred=map_centers[block]
        assert np.array_equal(pred,f['pred'])
        cost=exp2_cost(X,pred)
        assert abs(cost-row.cost)<1e-7
        tab=np.zeros((Z*q,k),int)
        np.add.at(tab,(block,oracle),1)
        purity=100*tab.max(1).sum()/len(X)
        assign=exp2_author.get_clustering(X,cen)
        nearest=exp2_cost(X,assign)
        # diagnostic: only change assignment to nearest global, same original centers
        center_sse=float(np.square(X-cen[assign]).sum())
        loss_pct=100*(cost/basecost-1)
        reached=b[b.cost<=cost]['round'].min()
        # Construction based on Algorithm 2, steps 2-7, with author's starting device.
        init=loc[:q].copy()
        while len(init)<k:
            a=cdist(loc,init).min(axis=1).argmax()
            init=np.vstack((init,loc[a]))
        single=exp2_cost(X,exp2_author.get_clustering(loc,init)[block])
        rows.append(dict(dataset=name,local_k=q,seed=seed,unfragmented=(np.count_nonzero(sizes,axis=0)==1).sum(),
            avg_points_per_local=len(X)/(Z*q),local_purity_pct=purity,oracle_agree_pct=hungarian_agreement(oracle,pred),
            collapsed_devices=sum(np.unique(map_centers[z*q:(z+1)*q]).size<q for z in range(Z)),
            initial_sse=b.cost.iloc[0],final_sse=basecost,changed_last=b.changed.iloc[-1],first_at_most=reached,
            induced_sse=cost,relative_pct=loss_pct,mean_cost=cost/len(X),
            nearest_global_sse=nearest,nearest_rel_pct=100*(nearest/basecost-1),nearest_global_raw_sse=center_sse,
            one_lloyd_sse=single,one_lloyd_rel_pct=100*(single/basecost-1),nearest_reassigned_pct=(assign!=pred).mean()*100))
    return rows
with threadpool_limits(limits=1):
    table=pd.DataFrame([row for ds in cfg["panels"] for row in audit(ds)])
print(table.T.to_string())
table.to_csv(out/'diagnostics.csv',index=False,mode="x")
