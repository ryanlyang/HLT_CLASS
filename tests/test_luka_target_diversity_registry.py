import copy
import json
from pathlib import Path
import re

import pytest

from hlt_classification.luka_target_diversity_600k_hydra import contracts as c, registry as r
from hlt_classification.data.cache_contracts import with_content_hash


def test_plan_registry_and_true_dependencies():
    plan = Path(__file__).resolve().parents[1]/"docs/plans/LUKA_TARGET_DIVERSITY_600K_HYDRA_IMPLEMENTATION_PLAN.md"
    fixture = json.loads(re.search(r"~~~json\s*\n(.*?)\n~~~", plan.read_text(), re.S).group(1))
    assert r.design() == fixture
    assert len(r.fits()) == len(set(r.fits())) == 122
    dag = r.dependencies()
    assert dag["B00_s10"] == ()
    assert dag["B01_s11"] == ("teacher_U100_s10",)
    assert dag["teacher_U100_s10"] == ("teacher_OFFLINE_s10",)
    assert set(dag["X-C03_s11"]) == {"teacher_OFFLINE_s10", "teacher_U100_s10",
        "teacher_CONCAT_s10", "teacher_FUSION_s10", "teacher_T02_s10", "teacher_T06_s10", "teacher_Q01_s10"}
    assert all(not any(p.endswith("_s11") for p in ps) for ps in dag.values())
    assert not any("teacher_T12" in x or "teacher_Q09" in x or "teacher_Q10" in x for x in dag)
    assert sum(w for _, w in r.slots("Q03")) == 768
    assert sum(w for _, w in r.slots("Q04")) == 768


def test_contract_tampering_scope_and_sealed_roles():
    v = c.recipe()
    assert c.validate(v, "RECIPE") == v
    wrong = copy.deepcopy(v); wrong["final_test_accessed"] = True
    with pytest.raises(ValueError):
        c.validate(with_content_hash(wrong), "RECIPE")
    wrong = copy.deepcopy(v); wrong["parents"]["registry"] = "bad"
    with pytest.raises(ValueError):
        c.validate(with_content_hash(wrong), "RECIPE")
    with pytest.raises(ValueError):
        c.validate(c.artifact("FIT", technical=True), "FIT")
    for role in ("test", "final_test", "unused", "outside_validation"):
        with pytest.raises(PermissionError): c.role(role)
    with pytest.raises(ValueError): c.artifact("FINAL_TEST")
    with pytest.raises(ValueError): c.artifact("FIT", final_test_accessed=True)


def test_draw_endpoint_clock():
    assert c.position(128) == 128/600000
    assert c.learning_rate(c.position(128)) == 3e-4*(128/600000)/2
    assert c.learning_rate(2) == 3e-4
    assert c.learning_rate(20) == 1.5e-5
    assert c.ramp(3) == c.ramp(20) == 1
    assert 4687*128+64 == c.DRAWS
    assert ((c.DRAWS+127)//128)*20 == 93760
    for x in (0, -1, 12000001, True):
        with pytest.raises(ValueError): c.position(x)
