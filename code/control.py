"""A second-stage test. The generator is separate from all eight source files."""
from experiment import ROOT, Path, argparse, np, save, score, tango, SEED
from scipy.sparse.csgraph import connected_components
from analysis_tables import read


def sample(nclasses,seed,sigma):
    # Centers sit one unit apart along the sides of a regular polygon.
    t=np.arange(nclasses)*2*np.pi/nclasses
    mu=np.column_stack((np.cos(t),np.sin(t)))/(2*np.sin(np.pi/nclasses))
    y=np.repeat(np.arange(nclasses),60)
    noise=np.random.default_rng(seed).standard_normal((len(y),2))
    return (mu[y]+sigma*noise).astype(np.float32),y


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'rerun')
    out=p.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for K in (2,3,4,5,6):
        for i in range(10):
            seed=3000+100*K+i
            for sigma in (.08,.18,.32):
                X,y=sample(K,seed,sigma)
                g=tango.make_graph(X,20)
                c=connected_components(g.W>0,directed=False,return_labels=False)
                est,pred=tango.connected_gap(g,SEED)
                methods={'Connected':(est,pred)}
                for power in (1,4):
                    v,_=tango.estimate(g.W,power)
                    methods['Gap' if power==1 else 'Gap4']=(v,tango.partition(g,v,SEED))
                for method,(v,z) in methods.items():
                    rows.append(dict(K=K,k=20,seed=seed,sigma=sigma,n=len(y),m=len(g.W),
                                     components=c,method=method,estimate=v,hit=int(v==K),**score(y,z)))
    save(out/'polygon.csv',rows)
    summary=[]
    for sigma in (.08,.18,.32):
        for method in ('Gap','Gap4','Connected'):
            runs=[r for r in rows if (r['sigma'],r['method'])==(sigma,method)]
            summary.append(dict(sigma=sigma,method=method,n=len(runs),
                disconnected=sum(int(r['components']>1) for r in runs),
                hits=sum(r['hit'] for r in runs),fixed_two=sum(r['K']==2 for r in runs),
                ARI=np.mean([r['ARI'] for r in runs]),NMI=np.mean([r['NMI'] for r in runs]),
                ACC=np.mean([r['ACC'] for r in runs])))
    save(out/'polygon_summary.csv',summary)
    refs=[]
    for name in ('main','neighbors','noise','polygon'):
        records=read(out,name)
        rr=[r for r in records if r['method']=='Gap']
        refs.append(dict(experiment=name,n=len(rr),fixed_two=sum(int(r['K'])==2 for r in rr),
                    gap=sum(int(r['hit']) for r in rr),
                    gap4=sum(int(r['hit']) for r in records if r['method']=='Gap4')))
    save(out/'count_reference.csv',refs)

if __name__=='__main__':
    main()
