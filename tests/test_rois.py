import numpy as np

from src import rois


def test_atlas_shapes_and_names():
    labels = rois.load_parcel_labels()
    names = rois.load_parcel_names()
    assert labels.shape == (20484,)
    assert labels.min() == 0 and labels.max() == 360
    assert len(names) == 360 and names[0] == "L_V1" and names[180] == "R_V1" and names[359] == "R_p24"
    # left hemisphere vertices carry left ids only
    assert set(np.unique(labels[:10242])) <= set(range(0, 181))
    assert set(np.unique(labels[10242:])) <= {0} | set(range(181, 361))


def test_masks_nonempty_and_hemisphere_restriction():
    masks = rois.roi_vertex_masks()
    assert list(masks) == rois.ROI_IDS
    for roi, hemi, _, _ in rois.ROI_DEFS:
        m = masks[roi]
        assert m.sum() > 20, roi
        if hemi == "left":
            assert not m[10242:].any(), roi
    # V1 must not overlap FFA
    assert not (masks["V1"] & masks["FFA"]).any()


def test_aggregate_mean_and_zscore():
    masks = rois.roi_vertex_masks()
    T = 30
    preds = np.zeros((T, 20484), dtype=np.float32)
    preds[:, masks["V1"]] = np.arange(T)[:, None]
    agg = rois.aggregate(preds, masks, zscore=False)
    assert agg.shape == (T, len(rois.ROI_IDS))
    assert np.allclose(agg[:, rois.ROI_IDS.index("V1")], np.arange(T))
    assert np.allclose(agg[:, rois.ROI_IDS.index("A1")], 0)
    z = rois.aggregate(preds, masks, zscore=True)
    assert abs(z[:, 0].mean()) < 1e-9 and abs(z[:, 0].std() - 1) < 1e-6
