"""Statistics helpers: correlations, Fisher-z averaging, circular-shift permutation nulls,
clip-level bootstrap CIs, Benjamini-Hochberg FDR. Plain numpy; tested in tests/test_stats.py."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float); y = np.asarray(y, float)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(sps.spearmanr(x, y).statistic)


def fisher_z(r: np.ndarray) -> np.ndarray:
    r = np.clip(np.asarray(r, float), -0.99, 0.99)   # bound z at 2.65 so near-perfect pairs cannot dominate a mean
    return np.arctanh(r)


def fisher_mean(rs) -> float:
    """Average correlations through Fisher z (ignoring NaNs)."""
    rs = np.asarray(rs, float)
    rs = rs[~np.isnan(rs)]
    if rs.size == 0:
        return np.nan
    return float(np.tanh(fisher_z(rs).mean()))


def columnwise_pearson(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Pearson r between matching columns of X and Y, both (T, K)."""
    X = X - X.mean(0); Y = Y - Y.mean(0)
    denom = np.sqrt((X ** 2).sum(0) * (Y ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (X * Y).sum(0) / denom
    return r


def circular_shift_null(x: np.ndarray, y: np.ndarray, n_perm: int, rng: np.random.Generator,
                        min_shift: int = 5, stat=pearson) -> np.ndarray:
    """Null distribution of stat(x, roll(y, s)) over random circular shifts s (preserves
    autocorrelation within a clip). Shifts smaller than `min_shift` samples are excluded."""
    T = len(y)
    shifts = rng.integers(min_shift, T - min_shift, size=n_perm) if T > 2 * min_shift else rng.integers(1, T, size=n_perm)
    return np.array([stat(x, np.roll(y, int(s))) for s in shifts])


def perm_pvalue(observed: float, null: np.ndarray, alternative: str = "greater") -> float:
    null = null[~np.isnan(null)]
    if np.isnan(observed) or null.size == 0:
        return np.nan
    if alternative == "greater":
        return float((1 + (null >= observed).sum()) / (1 + null.size))
    if alternative == "two-sided":
        return float((1 + (np.abs(null) >= abs(observed)).sum()) / (1 + null.size))
    raise ValueError(alternative)


def bootstrap_ci(values_per_clip: np.ndarray, n_boot: int, rng: np.random.Generator,
                 agg=fisher_mean, ci: float = 0.95) -> tuple[float, float, float]:
    """Resample clips with replacement; returns (point, lo, hi)."""
    v = np.asarray(values_per_clip, float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boots = np.array([agg(v[i]) for i in idx])
    a = (1 - ci) / 2
    return float(agg(v)), float(np.nanquantile(boots, a)), float(np.nanquantile(boots, 1 - a))


def bh_fdr(pvals: np.ndarray, q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg. Returns (rejected mask, adjusted p-values). NaNs are kept as NaN / not rejected."""
    p = np.asarray(pvals, float)
    out_adj = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return np.zeros(p.shape, bool), out_adj
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    adj_full = np.empty(m); adj_full[order] = adj
    out_adj[ok] = adj_full
    rejected = np.zeros(p.shape, bool)
    rejected[ok] = adj_full <= q
    return rejected, out_adj


def hrf_spm(tr: float = 1.0, duration: float = 30.0) -> np.ndarray:
    """Canonical SPM double-gamma HRF sampled at `tr`."""
    t = np.arange(0, duration, tr)
    h = sps.gamma.pdf(t, 6) - sps.gamma.pdf(t, 16) / 6
    return h / h.sum()


def convolve_hrf(x: np.ndarray, tr: float = 1.0) -> np.ndarray:
    """HRF convolution with the pre-stimulus value held constant (edge padding). Zero padding would
    put a 7 s ramp from 0 at the start of every series, which coincides with an onset transient in
    TRIBE's output and produced spurious positive correlations in a first version of this analysis."""
    h = hrf_spm(tr)
    pad = int(round(len(h)))
    xp = np.concatenate([np.full(pad, x[0]), x])
    return np.convolve(xp, h)[pad: pad + len(x)]


def lagged(x: np.ndarray, lag: int) -> np.ndarray:
    """Shift x by `lag` samples (positive = x delayed), edge-padded so the length is preserved."""
    if lag == 0:
        return x.copy()
    if lag > 0:
        return np.concatenate([np.full(lag, x[0]), x[:-lag]])
    return np.concatenate([x[-lag:], np.full(-lag, x[-1])])


def n_eff_bartlett(x: np.ndarray, y: np.ndarray) -> float:
    """Effective number of independent samples for the correlation of two autocorrelated series (Bartlett's
    first-order approximation, N (1 - a b) / (1 + a b) with a, b the lag-1 autocorrelations)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return np.nan
    a = pearson(x[:-1], x[1:]); b = pearson(y[:-1], y[1:])
    if np.isnan(a) or np.isnan(b):
        return np.nan
    return float(len(x) * (1 - a * b) / (1 + a * b))


def partial_corr(x: np.ndarray, y: np.ndarray, *controls: np.ndarray) -> float:
    """Pearson correlation of x and y after regressing both on the control variables (with intercept)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    Z = np.column_stack([np.ones(len(x))] + [np.asarray(c, float) for c in controls])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return pearson(rx, ry)


def perm_pvalue_corr(x: np.ndarray, y: np.ndarray, n_perm: int, rng: np.random.Generator, *controls) -> float:
    """Two-sided permutation p-value for a (partial) correlation over n points, permuting y (and its controls
    stay attached to x)."""
    obs = partial_corr(x, y, *controls) if controls else pearson(x, y)
    null = np.array([(partial_corr(x, y[p], *controls) if controls else pearson(x, y[p]))
                     for p in (rng.permutation(len(x)) for _ in range(n_perm))])
    return perm_pvalue(obs, null, "two-sided")


def clip_swap_null(stat_fn, n_clips: int, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """Null for a within-clip statistic aggregated over clips: pair model A of clip i with model B of
    clip pi(i) for random derangements pi (no clip paired with itself). `stat_fn(pairs)` takes a list
    of (i, j) index pairs and returns the aggregated statistic. This null keeps every clip's own
    temporal structure (onset transients, autocorrelation, window boundaries) in both models."""
    out = np.empty(n_perm)
    for p in range(n_perm):
        while True:
            perm = rng.permutation(n_clips)
            if not np.any(perm == np.arange(n_clips)):
                break
        out[p] = stat_fn(list(zip(range(n_clips), perm)))
    return out
