"""Optional real-data checks using only the local public development bundle."""
from pathlib import Path
import numpy as np
import pytest

from hlt_classification.jetclass2_six import design as cfg, membership, views
from hlt_classification.jetclass2_trigger import public_data as src, public_views as reference, data as d

BASE=Path(__file__).resolve().parents[1]/"artifacts"
BUNDLE=BASE/"jetclass2_public_v1/bundle"
RECIPE=BASE/"jetclass2_loukas_trigger_check_v1/source"
pytestmark=pytest.mark.skipif(not (BUNDLE/"manifest.json").exists() or not (RECIPE/"make_trigger_view.py").exists(),
                              reason="Public development files and original trigger recipe required")


@pytest.fixture(scope="module")
def registered():
    m=membership.freeze(BUNDLE)
    assert m["content_hash"]==cfg.MEMBERSHIP
    return m,src.registered(BUNDLE,cfg.BUNDLE)


def test_exact_public_counts(registered):
    m,b=registered
    full=membership.validate(m,b,False)
    mini=membership.validate(m,b,True)
    assert len(full["rows"])==56
    assert full["quotas"]==dict(train=[379042,19934,20005,19978,40546,20495],
                                 validation=[151651,7918,8063,8035,15983,8350])
    assert mini["quotas"]==dict(train=[960]*6,validation=[96]*6)
    assert set(r["role"] for r in mini["rows"])=={"train","validation"}


def test_paired_real_recipes(registered):
    m,b=registered
    recipe=d.load_recipe(RECIPE)
    distinct=set()
    counts={v:0 for v in cfg.VIEWS}
    for row in m["mini"]["rows"]:
        source=b["shards"][row["index"]]
        with np.load(reference.offline_path(BUNDLE,source),allow_pickle=False) as f:
            a=dict(f)
        ids=d.split_registry.unpack_entries(row["mask"],100000)
        data=reference.slice_rows(a,np.searchsorted(a["entries"],ids))
        views.verify(data,row)
        direct=reference.generate(data,recipe,source["flip"])["direct"]
        hidden={k:x for k,x in data.items() if k not in ("labels","entries")}
        results={}
        for v in cfg.VIEWS:
            result=views.trigger(hidden,recipe,source["flip"],v)
            counts[v]+=result["values"].shape[1]
            again=views.trigger(data,recipe,source["flip"],v)
            assert all(np.array_equal(result[k],again[k]) for k in result)
            assert len(np.diff(result["offsets"]))==len(ids)
            assert np.all(np.diff(result["offsets"])>0)
            results[v]=result
        assert all(np.array_equal(direct[k],results["Direct"][k]) for k in direct)
        assert np.array_equal(results["Soft"]["offsets"],results["IP"]["offsets"])
        assert np.array_equal(results["Soft"]["values"][:10],results["IP"]["values"][:10])
        for name in cfg.VIEWS:
            for other in cfg.VIEWS:
                if not np.array_equal(results[name]["values"],results[other]["values"]):
                    distinct.add((name,other))
    assert len(distinct)==30
    assert counts==dict(Direct=287627,Soft=293175,Crowd=287357,IP=293175,Cells=269074,Combined=261017)
