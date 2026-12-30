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

# Hold features, oracle, k-FED initialization seed and distributed reference fixed.
# Only vary partition RNG and number of devices. Compare paired costs to the existing fixed final baseline.
settings=[31,35,50]
seeds=list(range(66,71))
rows=[]
with threadpool_limits(limits=1):
    for name,panel in cfg['panels'].items():
        X,ids,oracle=exp3_inputs(name,ref,c2)
        orig=allrows.loc[allrows.dataset==name]
        basecost=orig[orig.method=='distributed'].cost.iloc[-1]
        for q in panel['k_primes']:
            for devices in settings:
                for s in seeds:
                    parts=exp2_structured(oracle,devices,q,k,np.random.default_rng([s,q]))
                    assert np.array_equal(np.sort(np.concatenate(parts)),np.arange(len(X)))
                    np.random.seed(seed)
                    loc,cen=exp2_author.kfed([X[idx] for idx in parts],dev_k=q,k=k)
                    idsmap=exp2_author.get_clustering(loc,cen).reshape(devices,q)
                    pred=np.empty(len(X),int)
                    for z,idx in enumerate(parts):
                        pred[idx]=idsmap[z,exp2_author.get_clustering(X[idx],loc[z*q:(z+1)*q])]
                    if devices==Z and s==seed:
                        f=np.load(base/f'{name}_k{q}.npz')
                        np.testing.assert_array_equal(pred,f['pred'])
                    nearest=exp2_author.get_clustering(X,cen)
                    cost=exp2_cost(X,pred)
                    alt=exp2_cost(X,nearest)
                    rows.append(dict(dataset=name,local_k=q,devices=devices,algorithm_seed=seed,partition_seed=s,
                           reference_sse=basecost,induced_sse=cost,relative_pct=(cost/basecost-1)*100,
                           nearest_sse=alt,nearest_relative_pct=(alt/basecost-1)*100,nonempty_k=len(np.unique(pred)),
                           nearest_nonempty_k=len(np.unique(nearest))))
            print(name,q,len(rows),"/90",flush=True)
            pd.DataFrame(rows).to_csv(out/'partitions.csv',index=False)
table=pd.DataFrame(rows)
summary=table.groupby(['dataset','local_k','devices']).agg(n=('relative_pct','size'),mean=('relative_pct','mean'),std=('relative_pct','std'),minimum=('relative_pct','min'),maximum=('relative_pct','max'),nearest=('nearest_relative_pct','mean'),nearest_std=('nearest_relative_pct','std'))
summary.to_csv(out/'summary.csv', mode='x')
print(summary.round(3).to_string())

