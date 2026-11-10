import json

import jsonschema
import pytest

from src import prompts, vlm_client
from src.rois import ROI_IDS


def good(n=15):
    return {"t": list(range(n)), "roi": [[5] * len(ROI_IDS)] * n, "ann": [[0] * len(prompts.ANN_IDS)] * n,
            "desc": ["a face talking"] * n}


def test_schema_accepts_valid_and_rejects_invalid():
    s = prompts.schema(15)
    jsonschema.validate(good(), s)
    bad = good(); bad["roi"][0] = [5] * (len(ROI_IDS) - 1)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, s)
    bad = good(); bad["ann"][3][0] = 12          # out of range
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, s)
    bad = good(14)                                # wrong length
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, s)
    bad = good(); bad["roi"][2][1] = 4.5          # non-integer
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, s)


def test_prompt_lists_every_roi_and_annotation_in_order():
    sp = prompts.SYSTEM_DIRECT
    pos = [sp.index(f"{i + 1}. {roi}:") for i, roi in enumerate(ROI_IDS)]
    assert pos == sorted(pos)
    for k in prompts.ANN_IDS:
        assert f" {k}:" in sp
    assert str(len(ROI_IDS)) in sp and str(len(prompts.ANN_IDS)) in sp


def test_cache_key_is_deterministic_and_sensitive():
    body = {"model": "m", "messages": [{"role": "user", "content": "x"}], "temperature": 0}
    k1 = vlm_client._key(body)
    k2 = vlm_client._key(json.loads(json.dumps(body)))
    assert k1 == k2 and len(k1) == 32
    body["temperature"] = 0.7
    assert vlm_client._key(body) != k1


def test_usd_accounting_splits_cached_tokens():
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 600}}
    usd = vlm_client._usd(usage)
    assert usd == pytest.approx(400 * 0.15e-6 + 600 * 0.03e-6 + 100 * 0.5e-6)
