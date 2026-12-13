import os
import sys
import importlib.metadata
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import environment,contracts as c


def distribution(root,name,version):
    folder=root/(name.replace("-","_")+"-"+version+".dist-info")
    folder.mkdir(parents=True)
    (folder/"METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",encoding="utf-8")
    (folder/"LICENSE").write_text("Synthetic license fixture\n",encoding="utf-8")
    (folder/"RECORD").write_text("".join(f"{folder.name}/{name},,\n" for name in ("METADATA","LICENSE","RECORD")),encoding="utf-8")
    return folder


@pytest.fixture
def installed_fixture(tmp_path,monkeypatch):
    root=tmp_path/"site-packages"; root.mkdir()
    weaver=root/"weaver"; weaver.mkdir(); (weaver/"__init__.py").write_text("# fixture\n")
    torch_root=root/"torch"; torch_root.mkdir(); (torch_root/"__init__.py").write_text("# fixture\n")
    (torch_root/"_C.so").write_bytes(b"compiled fixture")
    (torch_root/"lib").mkdir(); (torch_root/"lib/libtorch.so").write_bytes(b"library fixture")
    distribution(root,"weaver-core","0.5.3"); distribution(root,"torch","2.5.1")
    fake=SimpleNamespace(__file__=str(torch_root/"__init__.py"),__version__="2.5.1",
        _C=SimpleNamespace(__file__=str(torch_root/"_C.so")),version=SimpleNamespace(cuda="11.8"),
        backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda:90100)))
    monkeypatch.setitem(sys.modules,"torch",fake)
    actual=importlib.util.find_spec
    monkeypatch.setattr(environment.importlib.util,"find_spec",lambda name:SimpleNamespace(submodule_search_locations=[str(weaver)]) if name=="weaver" else actual(name))
    monkeypatch.setattr(environment.site,"getsitepackages",lambda:[str(root),str(root)])
    monkeypatch.setattr(environment.sysconfig,"get_path",lambda name:str(root))
    return root,weaver,torch_root


def test_installed_runtime_and_license_fingerprint_revalidation():
    value=environment.capture(source_hash="a"*64,technical=True)
    assert value["python"]["executable"]==os.path.abspath(sys.executable)
    assert value["contract"].endswith("_ENVIRONMENT/v3") and value["inventory_contract"]==environment.INVENTORY
    assert value["weaver"]["version"]==importlib.metadata.version("weaver-core") and value["weaver"]["licenses"] and value["torch"]["licenses"]
    assert environment.verify(value,source_hash="a"*64,technical=True)==value
    tampered={k:v for k,v in value.items() if k not in ("contract","schema_version","content_hash","scope","parents",*c.FLAGS)}
    tampered["weaver"]=dict(value["weaver"],version="different")
    changed=c.artifact("ENVIRONMENT",parents=value["parents"],technical=True,**tampered)
    with pytest.raises(ValueError): environment.verify(changed,source_hash="a"*64,technical=True)


def test_lazy_vendor_discovery_does_not_change_installed_inventory(installed_fixture,tmp_path,monkeypatch):
    before=environment.capture(source_hash="a"*64,technical=True)
    vendor=tmp_path/"bundled_vendor"; vendor.mkdir()
    distribution(vendor,"autocommand","2.2.2")
    distribution(vendor,"packaging","26.3")
    monkeypatch.setattr(sys,"path",[*sys.path,str(vendor)])
    assert any(str(Path(d.locate_file("")).resolve())==str(vendor.resolve()) for d in importlib.metadata.distributions())
    after=environment.capture(source_hash="a"*64,technical=True)
    assert before==after
    assert environment.verify(before,source_hash="a"*64,technical=True)==before


@pytest.mark.parametrize("change",["installed_package","weaver_source","torch_binary"])
def test_real_installation_changes_remain_rejected(installed_fixture,change):
    root,weaver,torch_root=installed_fixture
    before=environment.capture(source_hash="a"*64,technical=True)
    if change=="installed_package": distribution(root,"runtime-extra","1.0")
    elif change=="weaver_source": (weaver/"__init__.py").write_text("# changed source\n")
    else: (torch_root/"lib/libtorch.so").write_bytes(b"changed binary")
    with pytest.raises(environment.RuntimeDriftError) as error:
        environment.verify(before,source_hash="a"*64,technical=True)
    diagnostic=error.value.diagnostic()
    assert diagnostic["changed_fields"] and diagnostic["expected_environment"]==before
    assert diagnostic["observed_environment"]["content_hash"]!=before["content_hash"]
    assert any(change.split("_")[0] in item["path"] or "distributions" in item["path"] for item in diagnostic["changed_fields"])


@pytest.mark.parametrize("old_version",[1,2])
def test_old_runtime_contract_cannot_be_reused(installed_fixture,old_version):
    value=environment.capture(source_hash="a"*64,technical=True)
    old=dict(value,contract=c.PREFIX+f"_ENVIRONMENT/v{old_version}",schema_version=old_version)
    old=c.with_content_hash(old)
    with pytest.raises(ValueError): environment.verify(old,source_hash="a"*64,technical=True)


def test_runtime_preflight_preserves_rng_and_runs_no_update(monkeypatch):
    import random
    import numpy as np
    import torch
    from hlt_classification.luka_target_diversity_600k_hydra import native
    from hlt_classification.luka_target_diversity_600k_hydra.runtime_state import rng_state
    monkeypatch.setattr(native,"Native",lambda:torch.nn.Linear(2,6))
    seen=[]
    monkeypatch.setattr(environment,"verify",lambda value,**kwargs:seen.append(value))
    def forbidden_step(*args,**kwargs): raise AssertionError("Preflight must never train")
    monkeypatch.setattr(torch.optim.AdamW,"step",forbidden_step)
    before=rng_state(); value=c.artifact("ENVIRONMENT",parents=dict(source="a"*64),technical=True)
    assert environment.preflight(value,source_hash="a"*64,technical=True)==value
    after=rng_state()
    assert seen==[value] and before["python"]==after["python"]
    np.testing.assert_array_equal(before["numpy"][1],after["numpy"][1])
    torch.testing.assert_close(before["torch"],after["torch"],rtol=0,atol=0)


def test_setup_preflight_failure_is_durable_before_population_reads(tmp_path,monkeypatch):
    from hlt_classification.luka_target_diversity_600k_hydra import workers,artifacts as a
    src=c.artifact("SOURCE",technical=True,committed_exactly=False,remote_containment=[])
    a.publish(tmp_path,"control/source.json",src)
    env=c.artifact("ENVIRONMENT",parents=dict(source=src["content_hash"]),technical=True,marker="expected")
    changed=c.artifact("ENVIRONMENT",parents=env["parents"],technical=True,marker="changed")
    monkeypatch.setattr(workers.source,"verify",lambda *args,**kwargs:src)
    monkeypatch.setattr(environment,"capture",lambda **kwargs:env)
    def failed(*args,**kwargs): raise environment.RuntimeDriftError(env,changed)
    monkeypatch.setattr(environment,"preflight",failed)
    def forbidden(*args,**kwargs): raise AssertionError("Population must not be read before preflight")
    monkeypatch.setattr(workers.population,"bind",forbidden)
    with pytest.raises(environment.RuntimeDriftError):
        workers.setup(tmp_path,project=tmp_path,dataset=tmp_path/"data",original_population=tmp_path/"pop",development=True)
    failure=a.read(tmp_path,"control/runtime_preflight_failure.json")
    assert not failure["passed"] and not failure["particle_reads"] and failure["learning_updates"]==0
    assert failure["changed_fields"] and not (tmp_path/"population").exists()


def test_runtime_preflight_can_be_rechecked_in_same_fresh_execution(tmp_path,monkeypatch):
    from hlt_classification.luka_target_diversity_600k_hydra import workers,artifacts as a
    src=c.artifact("SOURCE",technical=True,committed_exactly=False,remote_containment=[])
    env=c.artifact("ENVIRONMENT",parents=dict(source=src["content_hash"]),technical=True)
    a.publish(tmp_path,"control/source.json",src)
    monkeypatch.setattr(workers.source,"verify",lambda *args,**kwargs:src)
    monkeypatch.setattr(environment,"capture",lambda **kwargs:env)
    monkeypatch.setattr(environment,"preflight",lambda value,**kwargs:value)
    first=workers.runtime_preflight(tmp_path,tmp_path,development=True)
    second=workers.runtime_preflight(tmp_path,tmp_path,development=True)
    assert first==second and first["passed"] and not first["acceptance_eligible"]


def test_qualification_runtime_guard_saves_exact_differences_before_data(tmp_path,monkeypatch):
    from hlt_classification.luka_target_diversity_600k_hydra import workers,artifacts as a
    src=c.artifact("SOURCE",committed_exactly=True,remote_containment=["fixture-only"])
    env=c.artifact("ENVIRONMENT",parents=dict(source=src["content_hash"]),marker="before")
    changed=c.artifact("ENVIRONMENT",parents=env["parents"],marker="after")
    a.publish(tmp_path,"control/source.json",src); a.publish(tmp_path,"control/environment.json",env)
    monkeypatch.setenv("SLURM_JOB_ID","424242")
    monkeypatch.setattr(workers.source,"verify",lambda *args,**kwargs:src)
    monkeypatch.setattr(workers.working_cache,"runtime",lambda *args:tmp_path/"working")
    def failed(*args,**kwargs): raise environment.RuntimeDriftError(env,changed)
    monkeypatch.setattr(environment,"verify",failed)
    def forbidden(*args,**kwargs): raise AssertionError("Runtime guard must precede population reads")
    monkeypatch.setattr(workers.population,"Population",forbidden)
    with pytest.raises(environment.RuntimeDriftError): workers.qualify(tmp_path,"teacher_OFFLINE_s11")
    failure=a.read(tmp_path,"technical/qualification/failures/teacher_OFFLINE_s11/424242.json")
    assert failure["error_type"]=="RuntimeDriftError" and failure["changed_fields"]
    assert failure["expected_environment"]==env and failure["observed_environment"]==changed
    assert not failure["acceptance_eligible"]


def test_rechecked_preflight_rejects_changed_runtime_without_rebinding(tmp_path,monkeypatch,installed_fixture):
    from hlt_classification.luka_target_diversity_600k_hydra import workers,artifacts as a
    src=c.artifact("SOURCE",technical=True,committed_exactly=False,remote_containment=[])
    env=environment.capture(source_hash=src["content_hash"],technical=True)
    a.publish(tmp_path,"control/source.json",src)
    a.publish(tmp_path,"control/environment.json",env)
    monkeypatch.setattr(workers.source,"verify",lambda *args,**kwargs:src)
    monkeypatch.setattr(environment,"preflight",environment.verify)
    distribution(installed_fixture[0],"new-installed-package","1.0")
    with pytest.raises(environment.RuntimeDriftError): workers.runtime_preflight(tmp_path,tmp_path,development=True)
    assert a.read(tmp_path,"control/environment.json")==env
    failure=a.read(tmp_path,"control/runtime_preflight_failure.json")
    assert failure["expected_environment"]==env and failure["changed_fields"]
