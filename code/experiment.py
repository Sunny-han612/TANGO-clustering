"""Reproduce the fixed-k experiments and perform paired label-free evaluations."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','LOKY_MAX_CPU_COUNT'):
    os.environ[name]='1'
from pathlib import Path
import argparse, csv, time, sys, hashlib, json, platform
import numpy as np
import scipy, sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.cluster import KMeans
import tango
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
KNN = {'DS1':20,'DS2':30,'DS3':70,'DS4':30,'wdbc':86,'heartEW':35,
       'banknote':66,'synthetic-control':18}
PUBLISHED = {'wdbc':(85.01,77.35,96.13),'heartEW':(39.40,30.70,81.48),
             'banknote':(96.53,93.59,99.13),'synthetic-control':(72.23,84.65,80.00)}
SEED = 2026


def load(name):
    a = np.loadtxt(DATA/(name+'.txt'))
    if not np.isfinite(a).all():
        raise ValueError(name)
    return a[:,:-1].astype(np.float32),a[:,-1].astype(int)


def score(y,z):
    # Noise points participate in graph construction but not external validation.
    ok = y!=-1
    y,z = y[ok],z[ok]
    _,a = np.unique(y,return_inverse=True)
    _,b = np.unique(z,return_inverse=True)
    C = np.zeros((a.max()+1,b.max()+1),int)
    np.add.at(C,(a,b),1)
    row,col = linear_sum_assignment(-C)
    return {'ARI':100*adjusted_rand_score(y,z),
            'NMI':100*normalized_mutual_info_score(y,z),
            'ACC':100*C[row,col].sum()/len(y)}


def save(path,rows):
    with path.open('w',encoding='utf-8',newline='') as fh:
        out = csv.DictWriter(fh,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def measure(name,X,y,k,seed,noise=0,trial=0,full=False):
    g = tango.make_graph(X,k)
    # All decisions for the automatic methods precede access to labels.
    estimates = {p:tango.estimate(g.W,p) for p in (1,4)}
    configs = {'Gap':estimates[1][0], 'Gap4':estimates[4][0]}
    pred = {c:tango.partition(g,c,seed) for c in set(configs.values())}
    K = len(np.unique(y[y!=-1]))
    if K>len(g.W):
        raise ValueError(f"{name}: K={K} exceeds {len(g.W)} centers for k={k}. No Known comparison.")
    configs['Known'] = K
    if K not in pred:
        pred[K] = tango.partition(g,K,seed)
    zs = {method:pred[c] for method,c in configs.items()}
    if full:
        zs['KMeans'] = KMeans(n_clusters=K,n_init=20,random_state=seed).fit_predict(X)
        configs['KMeans'] = K
    base = dict(dataset=name,k=k,noise=noise,trial=trial,seed=seed,n=len(X),
                evaluated=int((y!=-1).sum()),d=X.shape[1],m=len(g.W),K=K)
    rows = [dict(**base,method=t,estimate=configs[t],actual=len(np.unique(z)),
                 hit=int(configs[t]==K),**score(y,z)) for t,z in zs.items()]
    return rows,g,estimates,zs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'rerun')
    ap.add_argument('--quick',action='store_true',help='DS1 only, without stress tests')
    args = ap.parse_args()
    out=args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new empty output directory")
    out.mkdir(exist_ok=True,parents=True)
    t0=time.perf_counter()
    rows=[]; sensitivity=[]; detail=[]; spectra=[]; stability=[]
    for name,k in KNN.items():
        X,y=load(name)
        r,g,est,z=measure(name,X,y,k,SEED,full=True)
        rows.extend(r)
        np.savez_compressed(out/(name+'.npz'),X=X,y=y,sub=g.sub,centers=g.centers,
            W=g.W,raw_parent=g.raw_parent,parent=g.parent,density=g.density,
            typicality=g.typicality,**z)
        print(name,k,len(g.W),[(a['method'],a['estimate'],round(a['ARI'],3)) for a in r],flush=True)
        for p,(count,vals) in est.items():
            for j,v in enumerate(vals):
                spectra.append(dict(dataset=name,power=p,index=j+1,eigenvalue=v,
                    gap=vals[j+1]-v if j+1<len(vals) else '',selected=int(j+1==count)))
        if args.quick:
            break
        for k2 in (10,15,20,25,30,40,50,70):
            rr,_,_,_=measure(name,X,y,k2,SEED)
            sensitivity.extend(rr)
        if name.startswith('DS'):
            for rep in range(1,11):
                seed=SEED+rep
                e=np.random.default_rng(seed).standard_normal(X.shape)
                for noise in (.01,.03,.05):
                    X2=(X+noise*X.std(axis=0,dtype=float)*e).astype('float32')
                    rr,_,_,_=measure(name,X2,y,k,SEED,noise,rep)
                    for a in rr:
                        a['perturb_seed']=seed
                    detail.extend(rr)
    save(out/'main.csv',rows)
    save(out/'spectrum.csv',spectra)
    if not args.quick:
        save(out/'neighbors.csv',sensitivity)
        save(out/'noise.csv',detail)
        groups = sorted({(a['noise'],a['method']) for a in detail})
        for level,method in groups:
            u=[a for a in detail if (a['noise'],a['method'])==(level,method)]
            stability.append(dict(noise=level,method=method,n=len(u),
                hits=sum(a['hit'] for a in u),ARI=np.mean([a['ARI'] for a in u]),
                NMI=np.mean([a['NMI'] for a in u]),ACC=np.mean([a['ACC'] for a in u]),
                SD_ARI=np.std([a['ARI'] for a in u],ddof=1)))
        save(out/'noise_summary.csv',stability)
    meta={'python':platform.python_version(),'system':platform.system(),
          'arch':platform.machine(),'numpy':np.__version__,'scikit-learn':sklearn.__version__,
          'scipy':scipy.__version__,'seed':SEED,'quick':args.quick,
          'elapsed_seconds':round(time.perf_counter()-t0,3),
          'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in DATA.glob('*.txt')}}
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('elapsed (s)',meta['elapsed_seconds'])
if __name__=='__main__':
    main()
