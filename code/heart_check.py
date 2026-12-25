"""Test sensitivity to precision, random seed, and equal-distance neighbors.
Does not replace the fixed protocol in experiment.py.
"""
from experiment import DATA, ROOT, Path, argparse, np, tango, save, score
from scipy.spatial.distance import cdist


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'rerun')
    out=parser.parse_args().out
    out.mkdir(exist_ok=True,parents=True)
    a=np.loadtxt(DATA/'heartEW.txt')
    y=a[:,-1].astype(int)
    rows=[]
    for dt in (np.float32,np.float64):
        X=a[:,:-1].astype(dt)
        d=np.sort(cdist(X,X),axis=1)
        near=int(np.isclose(d[:,34],d[:,35],rtol=0,atol=1.e-12).sum())
        g=tango.make_graph(X,35)
        for trial in range(20):
            seed=2026+trial
            for group in ['spectral','order']:
                if group=='spectral':
                    pred=tango.partition(g,2,seed)
                    m=len(g.W)
                else:
                    idx=np.random.default_rng(seed).permutation(len(X))
                    shuffled=tango.make_graph(X[idx],35)
                    pred=tango.partition(shuffled,2,2026)[np.argsort(idx)]
                    m=len(shuffled.W)
                rows.append(dict(precision=dt.__name__,factor=group,seed=seed,
                                 ties=near,m=m,**score(y,pred)))
        for factor in ('spectral','order'):
            v=np.array([a['ARI'] for a in rows if a['factor']==factor and a['precision']==dt.__name__])
            print(dt.__name__,near,factor,round(v.min(),4),round(v.mean(),4),round(v.max(),4),sum(abs(v-39.4)<.005))
    save(out/'heart_diagnostic.csv',rows)
if __name__=='__main__':
    main()
