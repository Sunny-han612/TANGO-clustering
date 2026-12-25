"""TANGO reconstruction and an unsupervised eigengap extension.

Source of the mathematical definitions: Ma, Long & Meng (ICML 2025).
This small-data implementation uses a max-min Floyd closure on subclusters.
No function in this module takes the ground-truth sample labels.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import SpectralClustering

EPS = 1.e-15


@dataclass
class Graph:
    centers: np.ndarray
    sub: np.ndarray       # sample -> center index, not the input sample's row number
    W: np.ndarray         # path similarity between centers
    density: np.ndarray
    typicality: np.ndarray
    raw_parent: np.ndarray
    parent: np.ndarray


def shared_graph(X, k):
    """Symmetrized shared-kNN affinity. The query includes self as in the demo."""
    n = len(X)
    if X.ndim != 2 or not 2 <= k <= n or not np.isfinite(X).all():
        raise ValueError('Need finite 2-D samples and 2 <= k <= n.')
    distances, nn = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    scale = distances.max()
    if scale <= 0:
        raise ValueError('The neighborhood scale is zero.')
    # Dense tables are intentional for these small benchmarks.
    d = np.full((n, n), np.inf, dtype=np.float64)
    d[np.arange(n)[:,None], nn] = np.linalg.norm(
        X[nn]-X[:,None,:], axis=-1) / scale
    A = np.zeros_like(d)
    for i, nbr in enumerate(nn):
        # Non-shared neighbors have infinite distance and contribute exp(-inf)=0.
        z = (d[i,nbr][None,:] + d[np.ix_(nbr,nbr)]) / 2
        A[i,nbr] = np.exp(-np.square(z)).sum(axis=1)
    A = np.maximum(A, A.T)
    A /= A.max()
    np.fill_diagonal(A, 1 + EPS)
    return A


def paths(A, rho, sub):
    """Widest path: after adding vertex h, a -> h -> b may raise the bottleneck."""
    m = int(sub.max()) + 1
    W = np.zeros((m, m))
    i,j = np.nonzero(np.triu(A, k=1))
    w = A[i,j]*rho[i]*rho[j]
    np.maximum.at(W,(sub[i],sub[j]),w)
    W = np.maximum(W,W.T)
    np.fill_diagonal(W, 1 + EPS)
    for h in range(m):
        np.maximum(W, np.minimum(W[:,h,None],W[None,h,:]), out=W)
    return W


def make_graph(X, k):
    A = shared_graph(np.asarray(X),k)
    n = len(A)
    ordered = []
    for row in A:
        ids = np.flatnonzero(row)
        ordered.append(ids[np.argsort(-row[ids])])
    rho = np.array([A[i,z[:k]].sum() for i,z in enumerate(ordered)])
    rho /= rho.max()
    raw = np.arange(n)
    rank = np.zeros(n, int)
    for i, ids in enumerate(ordered):
        valid = np.flatnonzero(rho[ids] > rho[i])
        if valid.size:
            rank[i] = valid[0]
            raw[i] = ids[valid[0]]
    weights = np.exp(-np.square(rank / max(1,rank.max())))
    order = np.argsort(rho)
    typ = rho.copy()
    for i in order:
        if raw[i] != i:
            typ[raw[i]] += weights[i] * typ[i]
    parent = np.where(typ < typ[raw],raw,np.arange(n))
    root = np.arange(n)
    for i in order[::-1]:
        root[i] = root[parent[i]]
    centers,sub = np.unique(root,return_inverse=True)
    W = paths(A,rho,sub)
    return Graph(centers,sub,W,rho,typ,raw,parent)


def spectrum(W, power=1):
    """Power applies only to count selection, not the final clustering."""
    if not np.isfinite(power) or power <= 0:
        raise ValueError("Power must be positive and finite.")
    a = np.power(W, power) + EPS
    np.fill_diagonal(a,0.)
    if len(a) == 1:
        return np.array([0.])
    inv = 1 / np.sqrt(a.sum(axis=1))
    L = np.eye(len(a)) - inv[:,None]*a*inv
    return np.linalg.eigvalsh(L)


def estimate(W,power=1):
    """Assume at least two groups when possible. Ties favor smaller counts."""
    lam = spectrum(W,power)
    if len(W)<=2:
        return len(W),lam
    return 2 + int(np.argmax(np.diff(lam)[1:])),lam


def partition(g,K,seed=2026):
    """Label transfer from center space. K=m yields singleton center groups."""
    m = len(g.W)
    if not 1<=K<=m:
        raise ValueError(f'K={K}, centers={m}')
    if K==1:
        return np.zeros(len(g.sub),int)
    if K==m:
        return g.sub.copy()
    spec = SpectralClustering(n_clusters=K,affinity='precomputed',
                              n_init=10,random_state=int(seed))
    return spec.fit_predict(g.W+EPS)[g.sub]


def predict(X,k=20,power=1,seed=2026):
    g = make_graph(X,k)
    count,_ = estimate(g.W,power)
    return count,partition(g,count,seed)


def connected_gap(g,seed=2026):
    """Connected variant. Use the support of W *before* adding EPS."""
    from scipy.sparse.csgraph import connected_components
    c,comp=connected_components(g.W>0,directed=False)
    if c>1:
        return int(c),comp[g.sub]
    count,_=estimate(g.W)
    return count,partition(g,count,seed)
