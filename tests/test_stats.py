import numpy as np
import pytest

from src import stats as st


def test_pearson_and_spearman_basic():
    x = np.arange(10.0)
    assert st.pearson(x, 2 * x + 1) == pytest.approx(1.0)
    assert st.pearson(x, -x) == pytest.approx(-1.0)
    assert np.isnan(st.pearson(x, np.ones(10)))
    assert st.spearman(x, x ** 3) == pytest.approx(1.0)


def test_fisher_mean_matches_single_and_symmetric():
    assert st.fisher_mean([0.5]) == pytest.approx(0.5)
    assert st.fisher_mean([0.5, -0.5]) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(st.fisher_mean([np.nan]))
    assert st.fisher_mean([0.3, np.nan, 0.3]) == pytest.approx(0.3)


def test_columnwise_pearson():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4)); Y = X * np.array([1, -1, 2, 0.5]) + rng.normal(scale=0.01, size=(50, 4))
    r = st.columnwise_pearson(X, Y)
    assert np.allclose(np.abs(r), 1, atol=1e-3) and r[1] < 0


def test_circular_null_is_centered_and_pvalue_calibrated():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    y = np.roll(x, 0) + rng.normal(scale=0.5, size=200)
    null = st.circular_shift_null(x, y, 500, rng)
    assert abs(null.mean()) < 0.05
    assert st.perm_pvalue(st.pearson(x, y), null) < 0.01
    # unrelated signals -> p roughly uniform; just check it is not tiny
    z = rng.normal(size=200)
    assert st.perm_pvalue(st.pearson(x, z), st.circular_shift_null(x, z, 500, rng)) > 0.01


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(2)
    vals = rng.normal(0.3, 0.1, size=24)
    point, lo, hi = st.bootstrap_ci(vals, 500, rng)
    assert lo <= point <= hi and hi - lo < 0.2


def test_bh_fdr_known_example():
    p = np.array([0.001, 0.01, 0.03, 0.04, 0.2, np.nan])
    rej, adj = st.bh_fdr(p, q=0.05)
    assert rej.tolist() == [True, True, True, True, False, False]
    assert adj[0] == pytest.approx(0.005) and np.isnan(adj[5])
    # adjusted p are monotone in p
    assert np.all(np.diff(adj[:5]) >= -1e-12)


def test_hrf_and_lag():
    h = st.hrf_spm()
    assert h.sum() == pytest.approx(1.0) and np.argmax(h) == 5
    x = np.arange(6.0)
    assert st.lagged(x, 2).tolist() == [0, 0, 0, 1, 2, 3]
    assert st.lagged(x, -2).tolist() == [2, 3, 4, 5, 5, 5]
    c = st.convolve_hrf(np.r_[0.0, 1.0, np.zeros(28)])
    assert c.shape == (30,) and np.argmax(c) == 6
    # edge padding: a constant series stays constant (no onset ramp)
    assert np.allclose(st.convolve_hrf(np.full(30, 3.0)), 3.0)
    # clip-swap null never pairs a clip with itself
    rng = np.random.default_rng(0)
    seen = []
    st.clip_swap_null(lambda pairs: seen.append(pairs) or 0.0, 6, 20, rng)
    assert all(i != j for pairs in seen for i, j in pairs)
