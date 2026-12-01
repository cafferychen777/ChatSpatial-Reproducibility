"""Count splitting / data thinning for label-free selection of spatial-domain configurations.

Split each raw count into independent folds (Poisson multinomial thinning, or
negative-binomial Dirichlet-multinomial splitting with a per-gene size estimated
once per section), cluster on the training fold through the benchmark pipeline,
and score the labels on the held-out fold with per-domain expression profiles
estimated on the training fold.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

PSEUDO = 10.0  # pseudo-UMIs per domain, spread by the global train profile (avoids log 0)


# --------------------------------------------------------------------------- NB size
def estimate_nb_size(X: sp.csr_matrix, coords: np.ndarray, k: int = 6, nbins: int = 20) -> np.ndarray:
    """Per-gene NB size r_g, method of moments around a local spatial mean.

    mean_ig = n_i * (average of x_jg / n_j over the k nearest spatial neighbours j != i).
    The local mean absorbs tissue structure without any clustering, so the excess
    variance is within-neighbourhood heterogeneity plus technical noise.
    phi_g = sum((x - mu)^2 - mu) / sum(mu^2), clipped, then replaced by the median
    within quantile bins of log mean expression (sctransform-style regularisation).
    """
    from sklearn.neighbors import NearestNeighbors
    X = sp.csr_matrix(X, dtype=np.float64)
    n = np.asarray(X.sum(1)).ravel()
    n[n == 0] = 1
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(coords)
    rows = np.repeat(np.arange(len(n)), k)
    W = sp.csr_matrix((np.full(rows.size, 1.0 / k), (rows, idx[:, 1:].ravel())), shape=(len(n), len(n)))
    P = sp.diags(1.0 / n) @ X                       # per-spot proportions
    Mu = sp.csr_matrix(sp.diags(n) @ (W @ P))       # local means, sparse
    G = X.shape[1]
    gmean = np.asarray(X.mean(0)).ravel()
    sx2 = np.asarray(X.multiply(X).sum(0)).ravel()
    sxmu = np.asarray(X.multiply(Mu).sum(0)).ravel()
    smu2 = np.asarray(Mu.multiply(Mu).sum(0)).ravel()
    smu = np.asarray(Mu.sum(0)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (sx2 - 2 * sxmu + smu2 - smu) / smu2
    phi[~(smu2 > 0)] = np.nan
    phi = np.clip(phi, 1e-3, 20.0)
    ok = np.isfinite(phi) & (gmean > 0)
    lm = np.log(gmean[ok])
    edges = np.quantile(lm, np.linspace(0, 1, nbins + 1))
    b = np.clip(np.searchsorted(edges, lm, side="right") - 1, 0, nbins - 1)
    phis = phi[ok].copy()
    for j in range(nbins):
        m = b == j
        if m.any():
            phis[m] = np.median(phi[ok][m])
    out = np.full(G, 1e3)  # genes with no counts: effectively Poisson
    out[ok] = 1.0 / phis
    return out


# --------------------------------------------------------------------------- splitting
def split_counts(X: sp.csr_matrix, eps: list[float], kind: str, rng: np.random.Generator,
                 size: np.ndarray | None = None) -> list[sp.csr_matrix]:
    """Split integer counts into len(eps) folds that sum to X.

    kind="pois": multinomial thinning (independent folds if X is Poisson).
    kind="nb":   Dirichlet-multinomial with concentration eps_m * size_g (independent
                 NB folds if X is NB with size_g; Neufeld et al. NB count splitting).
    """
    X = sp.csr_matrix(X)
    X.sum_duplicates()
    x = np.round(X.data).astype(np.int64)
    cols = X.indices
    eps = np.asarray(eps, dtype=float)
    assert abs(eps.sum() - 1) < 1e-9
    rem = x.copy()
    folds = []
    if kind == "nb":
        r = size[cols].astype(float)
        left = 1.0
        for m in range(len(eps) - 1):
            a = eps[m] * r
            bb = (left - eps[m]) * r
            p = rng.beta(a, bb)
            f = rng.binomial(rem, p)
            folds.append(f)
            rem = rem - f
            left -= eps[m]
    elif kind == "pois":
        left = 1.0
        for m in range(len(eps) - 1):
            f = rng.binomial(rem, min(1.0, eps[m] / left))
            folds.append(f)
            rem = rem - f
            left -= eps[m]
    else:
        raise ValueError(kind)
    folds.append(rem)
    out = []
    for f in folds:
        M = sp.csr_matrix((f.astype(np.float64), X.indices.copy(), X.indptr.copy()), shape=X.shape)
        M.eliminate_zeros()
        out.append(M)
    return out


# --------------------------------------------------------------------------- losses
class Scorer:
    """Held-out losses of a partition for one (train, test) split on one gene set.

    mu_ig = s_i * (eps_test / eps_train) * p_{k(i) g}, with s_i the train-fold count of
    spot i over the gene set and p_k the train-fold domain profile (shrunk toward the
    global train profile with PSEUDO pseudo-counts). Also the multinomial variant
    conditioning on the test-fold depth, and the naive in-sample Poisson deviance.
    """

    def __init__(self, Xtr: sp.csr_matrix, Xte: sp.csr_matrix, genes: np.ndarray, ratio: float,
                 size_test: np.ndarray, chunk: int = 2000):
        self.Xtr = sp.csr_matrix(Xtr[:, genes], dtype=np.float64)
        self.Xte = sp.csr_matrix(Xte[:, genes], dtype=np.float64)
        self.ratio = ratio
        self.r = np.asarray(size_test, dtype=float)
        self.str_ = np.asarray(self.Xtr.sum(1)).ravel()
        self.ste = np.asarray(self.Xte.sum(1)).ravel()
        self.pglob = np.asarray(self.Xtr.sum(0)).ravel() / self.str_.sum()
        self.chunk = chunk
        self.n, self.G = self.Xtr.shape
        # constants
        xd = self.Xte.data
        self.c_xlogx = float((xd * np.log(xd)).sum())
        self.sum_xte = float(xd.sum())
        self.logx1_te = self.Xte.copy()
        self.logx1_te.data = np.log1p(self.logx1_te.data)
        xt = self.Xtr.data
        self.c_xlogx_tr = float((xt * np.log(xt)).sum())

    def profiles(self, codes: np.ndarray, K: int):
        Z = sp.csr_matrix((np.ones(self.n), (codes, np.arange(self.n))), shape=(K, self.n))
        S = np.asarray((Z @ self.Xtr).todense())             # K x G train sums
        N = S.sum(1, keepdims=True)
        return (S + PSEUDO * self.pglob[None, :]) / (N + PSEUDO), Z

    def score(self, labels) -> dict:
        codes, uniq = _codes(labels)
        K = len(uniq)
        P, Z = self.profiles(codes, K)
        logP = np.log(P)
        s_hat = self.str_ * self.ratio
        out = {"K": K}
        # Poisson deviance (train-depth mean)
        Xte = self.Xte.tocoo()
        mu_nz = s_hat[Xte.row] * P[codes[Xte.row], Xte.col]
        sum_mu = float((s_hat * P[codes].sum(1)).sum())
        out["pois_dev"] = 2 * (self.c_xlogx - float((Xte.data * np.log(mu_nz)).sum()) - self.sum_xte + sum_mu) / (self.n * self.G)
        # multinomial NLL given test depth (profile renormalised over the gene set)
        lp_nz = logP[codes[Xte.row], Xte.col] - np.log(P.sum(1))[codes[Xte.row]]
        out["mult_nll"] = -float((Xte.data * lp_nz).sum()) / self.sum_xte
        # NB deviance and MSE on log1p, dense in gene chunks
        nb = 0.0
        mse = 0.0
        Xte_c = self.Xte.tocsc()
        L1 = self.logx1_te.tocsc()
        for g0 in range(0, self.G, self.chunk):
            g1 = min(self.G, g0 + self.chunk)
            mu = s_hat[:, None] * P[codes, g0:g1]
            x = Xte_c[:, g0:g1].toarray()
            r = self.r[None, g0:g1]
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = np.where(x > 0, x * np.log(x / mu), 0.0)
            nb += float((t1 - (x + r) * np.log((x + r) / (mu + r))).sum())
            mse += float(((L1[:, g0:g1].toarray() - np.log1p(mu)) ** 2).sum())
        out["nb_dev"] = 2 * nb / (self.n * self.G)
        out["mse_log"] = mse / (self.n * self.G)
        # naive: the same Poisson deviance on the training fold itself
        Xtr = self.Xtr.tocoo()
        mu_tr = self.str_[Xtr.row] * P[codes[Xtr.row], Xtr.col]
        sum_mu_tr = float((self.str_ * P[codes].sum(1)).sum())
        out["naive_pois_dev"] = 2 * (self.c_xlogx_tr - float((Xtr.data * np.log(mu_tr)).sum())
                                     - float(Xtr.data.sum()) + sum_mu_tr) / (self.n * self.G)
        return out


def _codes(labels):
    uniq, codes = np.unique(np.asarray(labels).astype(str), return_inverse=True)
    return codes, uniq
