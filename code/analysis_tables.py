"""Generate aggregate and cross-check tables from the raw trial logs."""
from experiment import ROOT, KNN, Path, PUBLISHED, save, argparse, csv, np
from collections import defaultdict


def read(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def aggregate(folder):
    main=read(folder,'main')
    scores=[]
    agreements=[]
    for data in ('main','neighbors','noise'):
        rows=read(folder,data)
        by_case=defaultdict(dict)
        for r in rows:
            by_case[r['dataset'],r['k'],r['noise'],r['trial']][r['method']]=r
        for method in ('Known','KMeans','Gap','Gap4'):
            runs=[a[method] for a in by_case.values() if method in a]
            if not runs:
                continue
            stats={col:np.mean([float(r[col]) for r in runs]) for col in ('ARI','NMI','ACC')}
            scores.append(dict(experiment=data,method=method,n=len(runs),
                hits=sum(int(r['hit']) for r in runs) if method.startswith('Gap') else '',
                **stats))
        for agree in (True,False):
            chosen=[row['Gap'] for row in by_case.values()
                    if (row['Gap']['estimate']==row['Gap4']['estimate'])==agree]
            agreements.append(dict(experiment=data,agreement=int(agree),n=len(chosen),
                hits=sum(int(r['hit']) for r in chosen),
                ARI=np.mean([float(r['ARI']) for r in chosen]) if chosen else ''))
    save(folder/'summary.csv',scores)
    save(folder/'agreement.csv',agreements)
    comp=[]
    for a in main:
        if a['dataset'] in PUBLISHED and a['method']=='Known':
            for col,val in zip(('ARI','NMI','ACC'),PUBLISHED[a['dataset']]):
                comp.append(dict(dataset=a['dataset'],metric=col,paper=val,
                                 measured=float(a[col]),difference_pp=float(a[col])-val))
    save(folder/'paper_comparison.csv',comp)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'rerun')
    aggregate(ap.parse_args().out)
