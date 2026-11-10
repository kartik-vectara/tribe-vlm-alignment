"""Tests for the analysis-level invariants the reviews asked for: flat ratings stay undefined under every
transform, RDMs never contain NaN-substituted entries, the leave-clip-out CV does not leak, the clip-block null
preserves within-clip structure, template removal, and the display-name map."""
import numpy as np
import pytest

from src import stats as st
from src.analysis import common as C
from src.analysis import e1_zero_shot as E1
from src.analysis import e2_mapping as E2
from src.analysis import e3_rsa as E3
from src.rois import ROI_IDS


def _fake_vlm(rng, T=30, K=21):
    return rng.integers(0, 10, size=(T, K)).astype(float)


def test_flat_rating_is_nan_under_every_transform():
    rng = np.random.default_rng(0)
    v = _fake_vlm(rng)
    v[C.VALID, 3] = 4.0                     # constant over the analysed seconds, varies before them
    v[:C.T0, 3] = [9, 9, 8, 7, 6][:C.T0] if C.T0 <= 5 else 9
    flat = np.zeros((1, 21), bool); flat[0] = v[C.VALID].std(0) == 0
    assert flat[0, 3] and not flat[0, 0]
    t = {"c": rng.normal(size=(30, 21))}
    for lag, hrf in ((0, False), (2, True), (-5, True)):
        vl = {"c": E1.transform(v, lag, hrf)}
        # the transformed series is NOT constant (HRF tail of the t<5 change leaks in) ...
        if hrf:
            assert vl["c"][C.VALID, 3].std() > 0
        # ... but the pair must still be undefined
        r = E1.r_matrix(vl, t, ["c"], flat)
        assert np.isnan(r[0, 3]) and not np.isnan(r[0, 0])
        R = E1.cross_r(vl, t, ["c"], flat)
        assert np.isnan(R[3]).all() and np.isfinite(R[0]).all()


def test_rdm_has_no_nan_and_rejects_constant_rows_for_correlation():
    X = np.zeros((6, 4)); X[3:] = 1.0        # two groups of identical constant rows
    d = E3.rdm(X, "euclidean")
    assert np.isfinite(d).all() and d[0] == 0.0          # identical rows are at distance 0, not 1
    with pytest.raises(AssertionError):
        E3.rdm(X, "correlation")                          # correlation distance is undefined for constant rows


def test_cv_predict_has_no_leakage_and_inner_folds_exclude_outer_test_clips():
    rng = np.random.default_rng(1)
    n_clips, T, d, k = 10, 20, 8, 3
    groups = np.repeat(np.arange(n_clips), T)
    X = rng.normal(size=(n_clips * T, d))
    Y = rng.normal(size=(n_clips * T, k))                # unrelated targets
    pred = E2.cv_predict(X, Y, groups, 5, [1.0, 10.0, 100.0, 1e4], record=False)
    r = E2.per_clip_r(pred, Y, groups)
    assert abs(np.nanmean(r)) < 0.1                       # no leakage: chance-level CV r
    # a real linear relation is recovered
    W = rng.normal(size=(d, k)); Y2 = X @ W + 0.1 * rng.normal(size=(n_clips * T, k))
    pred2 = E2.cv_predict(X, Y2, groups, 5, [1.0, 10.0, 100.0], record=False)
    assert np.nanmean(E2.per_clip_r(pred2, Y2, groups)) > 0.9
    # per-target alphas: shape and finiteness
    assert pred2.shape == Y2.shape and np.isfinite(pred2).all()
    # inner folds never contain outer test clips (GroupKFold on the training subset only)
    from sklearn.model_selection import GroupKFold
    for tr, te in GroupKFold(5).split(X, Y, groups):
        for itr, ite in GroupKFold(3).split(X[tr], Y[tr], groups[tr]):
            assert not set(groups[tr][ite]) & set(groups[te])


def test_permute_clips_is_a_derangement_preserving_blocks():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(6), 4)
    Y = np.repeat(np.arange(6), 4)[:, None].astype(float) * 10 + np.tile(np.arange(4), 6)[:, None]
    Yp = E2.permute_clips(Y, groups, rng)
    for g in range(6):
        blk = Yp[groups == g, 0]
        src = int(blk[0] // 10)
        assert src != g and np.allclose(blk % 10, np.arange(4))   # whole block moved, order kept


def test_clip_block_null_preserves_within_clip_order_and_identity_reproduces_observed():
    rng = np.random.default_rng(3)
    cw = np.repeat(np.array(["a", "b", "c", "d"]), 3)
    Xa = rng.normal(size=(12, 5)); Xb = Xa + 0.1 * rng.normal(size=(12, 5))
    base = E3.rdm(Xa, "euclidean"); obs = E3.rsa_stat(base, E3.rdm(Xb, "euclidean"))
    orders = E3.block_orders(cw, 50, rng)
    for order in orders:
        # each block of three rows keeps its internal order and comes from one clip
        for j in range(4):
            blk = order[3 * j: 3 * j + 3]
            assert len(set(cw[blk])) == 1 and np.all(np.diff(blk) == 1)
    # the identity permutation reproduces the observed statistic
    ident = np.concatenate([np.where(cw == c)[0] for c in np.unique(cw)])
    assert E3.rsa_stat(base, E3.rdm(Xb[ident], "euclidean")) == pytest.approx(obs)
    # calibration: unrelated model -> p not tiny
    null = E3.clip_block_null(Xa, rng.normal(size=(12, 5)), cw, "euclidean", "euclidean", 200, rng)
    assert E3.pval(E3.rsa_stat(base, E3.rdm(rng.normal(size=(12, 5)), "euclidean")), null) > 0.01


def test_remove_template_removes_shared_component_and_global_signal_removal():
    rng = np.random.default_rng(4)
    tmpl = np.linspace(-1, 1, 30)[:, None] * np.ones((1, 21))
    series = {f"c{i}": tmpl + 0.3 * rng.normal(size=(30, 21)) for i in range(12)}
    out = C.remove_template(series)
    before = np.mean([st.pearson(series[c][C.VALID, 0], tmpl[C.VALID, 0]) for c in series])
    after = np.mean([st.pearson(out[c][C.VALID, 0], tmpl[C.VALID, 0]) for c in out])
    assert before > 0.8 and abs(after) < 0.3
    g = C.remove_global_signal({"c": rng.normal(size=(30, 21)) + rng.normal(size=(30, 1)) * 3})
    x = g["c"][C.VALID]
    assert abs(st.pearson(x.mean(1), x[:, 0])) < 0.5


def test_tribe_vertices_gap_interpolation(tmp_path, monkeypatch):
    seg = np.array([[t, 1.0] for t in range(30) if t not in (7, 12, 13)], np.float32)
    p = np.arange(len(seg), dtype=np.float32)[:, None] * np.ones((1, 20484), np.float32)
    np.savez(tmp_path / "x.npz", preds_noaudio=p, segments=seg)
    monkeypatch.setattr(C, "TRIBE_DIR", tmp_path)
    full = C.tribe_vertices("x", "noaudio", zscore=False)
    assert np.isfinite(full).all() and full.shape == (30, 20484)
    assert full[7, 0] == pytest.approx((full[6, 0] + full[8, 0]) / 2)


def test_display_names_cover_every_roi_and_n_eff():
    assert set(ROI_IDS) <= set(C.ROI_DISPLAY) and set(ROI_IDS) <= set(C.ROI_SHORT)
    assert "PCC_Prec" not in C.ROI_DISPLAY.values() and C.ROI_DISPLAY["FFA"] == "fusiform (FFC)"
    rng = np.random.default_rng(5)
    white = rng.normal(size=200)
    assert 150 < st.n_eff_bartlett(white, rng.normal(size=200)) < 260
    smooth = np.convolve(rng.normal(size=400), np.ones(10) / 10, mode="valid")[:200]
    assert st.n_eff_bartlett(smooth, smooth + 0.1 * rng.normal(size=200)) < 60
