"""Shakespeare-only client selection runs for Figure 4. Uses the local LEAF windows."""
import argparse
import hashlib
import importlib.util
import json
import tempfile
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
AUTHOR = ROOT/'kfed/fkms/algorithms.py'
FILES = [ROOT/'data'/f'shakespeare-{i}.parquet' for i in range(2)]
SEED = 66
METHODS = ['random','pow-d','pow-d+k-FED']


def data():
    rng = np.random.default_rng(SEED)
    ids = pq.read_table(FILES, columns=['character_id'])['character_id']
    users = rng.choice(sorted(pc.unique(ids).to_pylist()),109,replace=False)
    t = pq.read_table(FILES,columns=['character_id','x','y'],
                      filters=[('character_id','in',users.tolist())])
    uid = pc.index_in(t['character_id'],value_set=pa.array(users.tolist())).to_numpy()
    parts = [np.flatnonzero(uid==i) for i in range(109)]
    x,y = [np.frombuffer(''.join(t[c].to_pylist()).encode('ascii'),dtype=np.uint8) for c in ['x','y']]
    vocab = np.union1d(np.unique(x),np.unique(y))
    lookup = np.zeros(256,dtype=np.int64)
    lookup[vocab] = np.arange(len(vocab))
    probe = rng.choice(len(y),8192,replace=False)
    assert len(y)==374749 and len(vocab)==66 and sum(map(len,parts))==len(y)
    return lookup[x].reshape(-1,80), lookup[y], parts, probe


def features(x,parts,order):
    feats=[]
    for rows in parts:
        r=x[rows]
        codes=r[:,:81-order].copy()
        for j in range(1,order):
            codes *= 66
            codes += r[:,j:j+81-order]
        width=min(66**order,8192)
        hist=np.bincount((codes%width).ravel(),minlength=width)
        feats.append(hist/hist.sum())
    return np.stack(feats)


def groups(feat,mode):
    spec=importlib.util.spec_from_file_location("author",AUTHOR)
    author=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    # For k'=1 the only local prototype is the mean of all window histograms.
    # The server can center/normalize these means without further communication.
    a=feat.copy()
    if mode=='cosine':
        a -= a.mean(0)
        a /= np.linalg.norm(a,axis=1,keepdims=True).clip(1e-12)
    elif mode=='sqrt':
        a=np.sqrt(a)
    elif mode!='raw':
        raise ValueError(mode)
    np.random.seed(SEED)
    with threadpool_limits(1):
        local,centers=author.kfed([v[None,:] for v in a],dev_k=1,k=10)
    return author.get_clustering(local,centers)


def pool_for(step,sizes,power):
    weights=sizes.astype(float)**power
    return np.random.default_rng([SEED,step]).choice(len(sizes),20,replace=False,p=weights/weights.sum())


def diagnose():
    x,y,parts,probe=data()
    sizes=np.array(list(map(len,parts)))
    for order in [1,2,3]:
        a=features(x,parts,order)
        for mode in ['raw','sqrt','cosine']:
            g=groups(a,mode)
            mass=np.bincount(g,weights=sizes)/len(y)
            print(order,mode, sorted(np.bincount(g)), 'max%%: %.2f'%(100*max(mass)))
            for power in [1,.5,0]:
                coverage=np.array([len(np.unique(g[pool_for(i,sizes,power)])) for i in range(1,501)])
                print(' power',power,'mean',coverage.mean(),'P>=5',np.mean(coverage>=5),'only1',sum(coverage==1))


class CharModel(nn.Module):
    def __init__(self, emb):
        super().__init__()
        self.embedding=nn.Embedding(66,emb)
        self.lstm=nn.LSTM(emb,256,2,batch_first=True)
        self.fc=nn.Linear(256,66)

    def forward(self,x,all_steps=False):
        seq,_=self.lstm(self.embedding(x))
        return self.fc(seq if all_steps else seq[:,-1])


@torch.no_grad()
def losses(model,x,y,ids):
    # Fixed shapes avoid a new MPS LSTM graph for each last batch size.
    model.eval()
    values=[]
    for start in range(0,len(ids),256):
        rows=ids[start:start+256]
        j=np.resize(rows,256) if len(rows)<256 else rows
        pred=model(x[j])
        values.append(nn.functional.cross_entropy(pred,y[j],reduction='none')[:len(rows)])
    return torch.cat(values).cpu().numpy()


def select(method,model,x,y,parts,g,pool,step,args,recent):
    if method=='random':
        return pool[:args.clients]
    indices=[]
    for i in pool:
        client=parts[i]
        if args.score and len(client)>args.score:
            client=np.random.default_rng([SEED,step,i,77]).choice(client,args.score,replace=False)
        indices.append(client)
    sizes=np.array(list(map(len,indices)))
    loss=losses(model,x,y,np.concatenate(indices))
    means=np.add.reduceat(loss.astype(float),np.r_[0,sizes.cumsum()[:-1]])/sizes
    if not np.isfinite(means).all():
        raise FloatingPointError('non-finite candidate scores')
    rank=pool[np.argsort(-means,kind='stable')]
    if method=='pow-d':
        return rank[:args.clients]
    # Optional temporal filter in the k-FED arm only. Preserve descending
    # training loss within each tier and use the same candidate pool.
    if args.cooldown:
        recent_ids=set(i for subset in recent for i in subset)
        rank=sorted(rank,key=lambda i:i in recent_ids)
    chosen=[]
    seen=set()
    for i in rank:
        if g[i] not in seen:
            seen.add(g[i])
            chosen.append(i)
        if len(chosen)==args.clients:
            break
    return np.array((chosen+[i for i in rank if i not in chosen])[:args.clients])


def train_step(global_net,worker,optimizer,server,x,y,parts,chosen,step,args):
    avg=[torch.zeros_like(p) for p in global_net.parameters()]
    total=sum(len(parts[i]) for i in chosen)
    for i in chosen:
        worker.load_state_dict(global_net.state_dict())
        optimizer.state.clear()
        draws=np.random.default_rng([SEED,step,i]).choice(parts[i],(args.steps,args.batch))
        xb,yb=x[draws],y[draws]
        for xx,yy in zip(xb.unbind(),yb.unbind()):
            optimizer.zero_grad(set_to_none=True)
            if args.dense:
                # Auxiliary causal next-character supervision, no future context.
                target=torch.cat((xx[:,1:],yy[:,None]),dim=1)
                logits=worker(xx,True)
                loss=nn.functional.cross_entropy(logits.reshape(-1,66),target.flatten())
            else:
                loss=nn.functional.cross_entropy(worker(xx),yy)
            loss.backward()
            if args.clip:
                nn.utils.clip_grad_norm_(worker.parameters(),args.clip)
            optimizer.step()
        with torch.no_grad():
            for acc,p in zip(avg,worker.parameters()):
                acc.add_(p,alpha=len(parts[i])/total)
    with torch.no_grad():
        for p,a in zip(global_net.parameters(),avg):
            if server is None:
                p.copy_(a)
            else:
                p.grad=p.detach()-a
    if server is not None:
        server.step()
        server.zero_grad(set_to_none=True)


def fit(method,x,y,parts,probe,g,args,path,signature):
    torch.manual_seed(SEED)
    model=CharModel(args.emb).to(args.device)
    worker=CharModel(args.emb).to(args.device)
    opt=torch.optim.SGD(worker.parameters(),lr=args.lr,momentum=args.momentum)
    server=torch.optim.Adam(model.parameters(),lr=args.server,eps=1e-5) if args.server else None
    records=[]
    recent=[]
    elapsed=0.
    if path.exists():
        ckpt=torch.load(path,map_location='cpu',weights_only=True)
        assert ckpt['signature']==signature and ckpt['method']==method
        model.load_state_dict(ckpt['model'])
        if server:
            server.load_state_dict(ckpt['server'])
        records=ckpt['records']
        recent=ckpt['recent']
        elapsed=ckpt['elapsed']
    sizes=np.array(list(map(len,parts)))
    start=perf_counter()
    print('start',method,len(records),args.rounds,flush=True)
    for step in range(len(records)+1,args.rounds+1):
        pool=pool_for(step,sizes,args.power)
        chosen=select(method,model,x,y,parts,g,pool,step,args,recent)
        if args.cooldown:
            recent=(recent+[chosen.tolist()])[-args.cooldown:]
        assert len(set(chosen))==args.clients and set(chosen)<=set(pool)
        train_step(model,worker,opt,server,x,y,parts,chosen,step,args)
        value=float(losses(model,x,y,probe).mean())
        if not np.isfinite(value):
            raise FloatingPointError((step,method))
        rec=dict(dataset='Shakespeare',method=method,round=step,training_loss=value,
                 pool_clusters=len(set(g[pool])),selected_clusters=len(set(g[chosen])),
                 selected_samples=int(sizes[chosen].sum()))
        records.append(rec)
        if step==1 or step%10==0 or step==args.rounds:
            seconds=elapsed+perf_counter()-start
            print(f'{method} {step}/{args.rounds} loss={value:.5f} time={seconds:.1f}s',flush=True)
            tmp=path.with_suffix('.part')
            torch.save(dict(signature=signature,method=method,model=model.state_dict(),
                            server=server.state_dict() if server else None,
                            records=records,recent=recent,elapsed=seconds),tmp)
            tmp.replace(path)
    return records,model


def digest(file):
    with open(file,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def run(args):
    work=args.scratch
    work.mkdir(parents=True,exist_ok=True)
    cfg={k:v for k,v in vars(args).items() if k!='scratch'}
    cfg.update(seed=SEED,files={f.name:digest(f) for f in FILES+[AUTHOR,Path(__file__)]})
    signature=json.dumps(cfg,sort_keys=True)
    manifest=work/'manifest.json'
    if manifest.exists() and manifest.read_text()!=signature:
        raise ValueError('checkpoint mismatch')
    manifest.write_text(signature)
    x,y,parts,probe=data()
    g=groups(features(x,parts,args.order),'cosine')
    print('groups',np.bincount(g),'data',x.shape,'device',args.device)
    x,y=torch.from_numpy(x).to(args.device),torch.from_numpy(y).to(args.device)
    results=[]
    full={}
    methods=METHODS if args.method=='all' else [args.method]
    for m in methods:
        result,model=fit(m,x,y,parts,probe,g,args,work/(m+'.pt'),signature)
        results.extend(result)
        if args.full:
            full[m]=float(losses(model,x,y,np.arange(len(y))).mean())
            print('full train',m,full[m])
    df=pd.DataFrame(results)
    assert not df.duplicated(['method','round']).any() and len(df)==len(methods)*args.rounds
    print(df.groupby('method').tail(20).groupby('method').mean(numeric_only=True).to_string())
    df.to_csv(work/'curves.csv',index=False)
    (work/'full.json').write_text(json.dumps(full))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scratch',type=Path)
    p.add_argument('--device',default='mps')
    p.add_argument('--order',type=int,default=2)
    p.add_argument('--power',type=float,default=.5)
    p.add_argument('--score',type=int,default=128)
    p.add_argument('--cooldown',type=int,default=0)
    p.add_argument('--clients',type=int,default=5)
    p.add_argument('--steps',type=int,default=5)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--rounds',type=int,default=500)
    p.add_argument('--dense',action='store_true')
    p.add_argument('--full',action='store_true')
    p.add_argument('--lr',type=float,default=.8)
    p.add_argument('--clip',type=float,default=0.)
    p.add_argument('--server',type=float,default=0.)
    p.add_argument('--momentum',type=float,default=0.)
    p.add_argument('--emb',type=int,default=8)
    p.add_argument('--method',choices=METHODS+['all'],default='all')
    run(p.parse_args())
