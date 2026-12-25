"""Optional fidelity check against the author's unmodified Python source."""
from experiment import KNN, SEED, load, save, score, tango, np, Path, argparse
import hashlib
from sklearn.metrics import adjusted_rand_score


def main():
    p=argparse.ArgumentParser()
    p.add_argument('repo',type=Path,help='Local SWJTU-ML/TANGO_code clone')
    p.add_argument('--out',type=Path,default=Path('author_check.csv'))
    args=p.parse_args()
    file=args.repo/'TANGO.py'
    b=file.read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
    blob=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
    if blob!='4706db5fd428712e9b9193f3f49c7b51a1fa7e7c':
        raise RuntimeError('Requested author revision 8ce4d38, check TANGO.py before importing')
    # Place the upstream folder first, then verify the resolved module path.
    import sys
    sys.path.insert(0,str(args.repo.resolve()))
    import TANGO as author
    if Path(author.__file__).resolve()!=file.resolve():
        raise ImportError(author.__file__)
    result=[]
    for name,k in KNN.items():
        X,y=load(name)
        W,leader,index=author.compute_threshold_matrix(X,k)
        sub=index[leader]
        K=len(np.unique(y[y!=-1]))
        np.random.seed(SEED)
        if len(W)<K:
            raise ValueError((name,len(W),K))
        z=author.SpectralClustering(n_clusters=K,affinity='precomputed').fit_predict(W+1e-15)[sub]
        g=tango.make_graph(X,k)
        pred=tango.partition(g,K,SEED)
        r=dict(dataset=name,k=k,K=K,m_author=len(W),m_ours=len(g.W),
               sub_ARI=adjusted_rand_score(sub,g.sub),
               max_error_W=np.max(abs(W-g.W)) if W.shape==g.W.shape else 'NA',
               partition_ARI=adjusted_rand_score(z,pred),**score(y,z))
        print(r,flush=True)
        result.append(r)
    save(args.out,result)

if __name__=='__main__':
    main()
