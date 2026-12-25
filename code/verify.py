"""Read-only checks of a full result directory, independent of the experiment code.

Only the eight primary data sets have per-sample predictions. For the other
experiments the checks cover design, logical invariants and reported aggregates,
not an independent rerun of clustering.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import laplacian
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix

ROOT = Path(__file__).resolve().parents[1]
NEIGHBORS = dict(DS1=20, DS2=30, DS3=70, DS4=30, wdbc=86, heartEW=35,
                 banknote=66, **{'synthetic-control': 18})
PAPER = {'wdbc': (85.01,77.35,96.13), 'heartEW': (39.40,30.70,81.48),
         'banknote': (96.53,93.59,99.13), 'synthetic-control': (72.23,84.65,80.)}
METRICS = ('ARI','NMI','ACC')
LEVELS = (.01,.03,.05)
POWERS = {'Gap':1,'Gap4':4}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare(row, **claims):
    for key, expected in claims.items():
        got = row[key]
        if isinstance(expected, str):
            valid = got == expected
        else:
            valid = math.isclose(float(got), float(expected), abs_tol=1e-8, rel_tol=0)
        check(valid, f'{key}: expected {expected}, got {got}; {row}')


def metrics(y, z):
    keep = y != -1
    a,b = y[keep],z[keep]
    c = contingency_matrix(a,b)
    acc = c[linear_sum_assignment(c, maximize=True)].sum()/len(a)
    return dict(ARI=100*adjusted_rand_score(a,b),
                NMI=100*normalized_mutual_info_score(a,b), ACC=100*acc)


def averages(rows):
    return {k:statistics.mean(float(r[k]) for r in rows) for k in METRICS}


def hits(rows):
    return sum(int(r['K']) == int(r['estimate']) for r in rows)


def verify(folder):
    def table(name, *keys):
        with (folder/(name+'.csv')).open(encoding='utf-8',newline='') as f:
            result = {}
            for row in csv.DictReader(f):
                idx = tuple(row[k] for k in keys)
                check(idx not in result, f'Duplicate row in {name}: {idx}')
                result[idx] = row
            return result

    info = json.loads((folder/'run.json').read_text(encoding='utf-8'))
    check(not info['quick'] and info['seed']==2026, 'Expected a full run with seed 2026')
    spec = table('spectrum','dataset','power','index')
    paper = table('paper_comparison','dataset','metric')
    author = (table('author_check','dataset') if (folder/'author_check.csv').exists() else None)
    check(len(paper)==12 and (author is None or len(author)==8), 'Comparison row count')
    facts = {}
    main = table('main','dataset','method')
    check(len(main)==32, 'Expected 32 primary predictions')
    for name,k in NEIGHBORS.items():
        file = ROOT/'data'/(name+'.txt')
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        check(digest==info['sha256'][file.name], f'Data checksum: {name}')
        source = np.loadtxt(file)
        with np.load(folder/(name+'.npz'), allow_pickle=False) as data:
            x,y,w,centers,sub = (data[key] for key in ('X','y','W','centers','sub'))
            np.testing.assert_array_equal(x,source[:,:-1].astype('float32'))
            np.testing.assert_array_equal(y,source[:,-1])
            m = len(centers)
            K = len(np.unique(y[y!=-1]))
            facts[name] = dict(n=len(y),d=x.shape[1],K=K,evaluated=int(sum(y!=-1)))
            check(w.shape==(m,m) and np.isfinite(w).all() and w.min()>=0 and
                  w.max()<=1+1e-12 and np.allclose(w,w.T,rtol=0,atol=1e-12), name+' W')
            np.testing.assert_allclose(w.diagonal(),1.,atol=1e-12,rtol=0)
            check(sub.shape==y.shape and sub.min()==0 and sub.max()==m-1, name+' sub')
            np.testing.assert_array_equal(sub[centers],np.arange(m))
            parent = data['parent']
            np.testing.assert_array_equal(sub[parent],sub)
            np.testing.assert_array_equal(np.flatnonzero(parent==np.arange(len(y))),centers)
            counts = dict(Known=K,KMeans=K)
            for method,p in POWERS.items():
                eigen = np.linalg.eigvalsh(laplacian(w**p+1.e-15,normed=True))
                gaps = np.diff(eigen)
                count = m if m<=2 else max(range(2,m),key=lambda c:gaps[c-1])
                counts[method] = count
                for j,val in enumerate(eigen,1):
                    compare(spec.pop((name,str(p),str(j))),eigenvalue=val,
                            gap=gaps[j-1] if j<m else '',selected=int(j==count))
            labels = {}
            for method,count in counts.items():
                z = data[method]
                check(z.shape==y.shape and z.dtype.kind in 'iu' and
                      len(np.unique(z))==count, name+' '+method+' labels')
                if method!='KMeans':
                    np.testing.assert_array_equal(z,z[centers][sub])
                    np.testing.assert_array_equal(z,labels.setdefault(count,z))
                compare(main[name,method],m=m,estimate=count,**metrics(y,z))
            known = metrics(y,data['Known'])
            if name in PAPER:
                for metric,ref in zip(METRICS,PAPER[name]):
                    compare(paper[name,metric],paper=ref,measured=known[metric],
                            difference_pp=known[metric]-ref)
            if author is not None:
                compare(author[name,],k=k,K=K,m_author=m,m_ours=m,sub_ARI=1,
                        partition_ARI=1,max_error_W=0,**known)
    check(not spec,'Unexpected spectrum entries')
    print('PASS: 8 data checksums and NPZ, 32 predictions, spectra, paper comparison; '
          + ('author checks verified' if author is not None else 'no optional author CSV'))

    totals = table('summary','experiment','method')
    agreement = table('agreement','experiment','agreement')
    countref = table('count_reference','experiment')
    noise_summary = table('noise_summary','noise','method')
    polygon_summary = table('polygon_summary','sigma','method')
    designs = {
        'main': [(n,k,0,0) for n,k in NEIGHBORS.items()],
        'neighbors': [(n,k,0,0) for n,k in product(NEIGHBORS,(10,15,20,25,30,40,50,70))],
        'noise': [(n,NEIGHBORS[n],s,t) for n,s,t in product(
            ('DS1','DS2','DS3','DS4'),LEVELS,range(1,11))],
        'polygon': [(K,3000+100*K+t,s) for K,t,s in product(range(2,7),range(10),(.08,.18,.32))]
    }
    for name,cases in designs.items():
        polygon = name=='polygon'
        keys = ('K','seed','sigma') if polygon else ('dataset','k','noise','trial')
        records = table(name,*keys,'method')
        methods = ['Gap','Gap4','Connected' if polygon else 'Known']
        if name=='main':
            methods.append('KMeans')
        check(len(records)==len(cases)*len(methods), name+' row count')
        groups = []
        for case in cases:
            group = {t:records[tuple(map(str,case))+(t,)] for t in methods}
            groups.append(group)
            g = group['Gap']
            m = int(g['m'])
            c = 1
            if polygon:
                K,seed,sigma = case
                c = int(g['components'])
                check(1<=c<=m, 'Invalid component count')
                meta = dict(n=K*60,k=20,components=c)
                compare(group['Connected'],estimate=c if c>1 else int(g['estimate']))
            else:
                ds,k,s,t = case
                meta = dict(**facts[ds],seed=2026)
                K = meta['K']
                if t:
                    meta['perturb_seed'] = 2026+t
            by_count = {}
            for method,r in group.items():
                v = int(r['estimate'])
                compare(r,**meta,m=m,hit=int(v==K))
                check(-100<=float(r['ARI'])<=100.00000001 and
                      all(-1e-8<=float(r[a])<=100.00000001 for a in ('NMI','ACC')),r)
                if method in POWERS:
                    check((m<=2 and v==m) or 2<=v<m,r)
                if not polygon:
                    compare(r,actual=v)
                    if method not in POWERS:
                        compare(r,estimate=K)
                if method!='KMeans' and not (method=='Connected' and c>1):
                    reference = by_count.setdefault(v,r)
                    compare(r,**{a:float(reference[a]) for a in METRICS})
        compare(countref.pop((name,)),n=len(cases),
                fixed_two=sum(int(t['Gap']['K'])==2 for t in groups),
                gap=hits([t['Gap'] for t in groups]),gap4=hits([t['Gap4'] for t in groups]))
        if not polygon:
            for agree in (0,1):
                chosen = [t['Gap'] for t in groups if
                          int(t['Gap']['estimate']==t['Gap4']['estimate'])==agree]
                compare(agreement.pop((name,str(agree))),n=len(chosen),hits=hits(chosen),
                        ARI=averages(chosen)['ARI'] if chosen else '')
        for method in methods:
            rows = [t[method] for t in groups]
            if not polygon:
                compare(totals.pop((name,method)),n=len(rows),**averages(rows),
                        hits=hits(rows) if method in POWERS else '')
            if name=='noise':
                for level in LEVELS:
                    pool = [r for r in rows if float(r['noise'])==level]
                    compare(noise_summary.pop((str(level),method)),n=len(pool),hits=hits(pool),
                            SD_ARI=statistics.stdev(float(r['ARI']) for r in pool),**averages(pool))
            if polygon:
                for level in (.08,.18,.32):
                    pool = [r for r in rows if float(r['sigma'])==level]
                    compare(polygon_summary.pop((str(level),method)),n=len(pool),hits=hits(pool),
                            disconnected=sum(int(r['components'])>1 for r in pool),
                            fixed_two=sum(int(r['K'])==2 for r in pool),**averages(pool))
        print(f'PASS: {name}, {len(records)} rows in {len(cases)} paired cases')
    check(not any((totals,agreement,countref,noise_summary,polygon_summary)), 'Extra summary rows')

    heart = table('heart_diagnostic','precision','factor','seed')
    raw = np.loadtxt(ROOT/'data'/'heartEW.txt')[:,:-1]
    for precision in ('float32','float64'):
        x = raw.astype(precision)
        d = np.sort(cdist(x,x),axis=1)
        ties = np.count_nonzero(abs(d[:,34]-d[:,35])<=1.e-12)
        spectral_m = int(heart[precision,'spectral','2026']['m'])
        for trial,factor in product(range(2026,2046),('spectral','order')):
            row = heart.pop((precision,factor,str(trial)))
            compare(row,ties=ties)
            check(2<=int(row['m'])<=len(x) and all(math.isfinite(float(row[a])) for a in METRICS),row)
            if factor=='spectral':
                compare(row,m=spectral_m)
                if trial==2026 and precision=='float32':
                    known = main['heartEW','Known']
                    compare(row,m=int(known['m']),**{a:float(known[a]) for a in METRICS})
    check(not heart,'Unexpected heart diagnostic rows')
    print('PASS: heart diagnostics (80 rows) and all summary tables')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results',help='Complete output directory to verify')
    verify(parser.parse_args().out)
