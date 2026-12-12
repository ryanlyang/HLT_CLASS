import os
import sys
import importlib.metadata
import pytest

from hlt_classification.luka_target_diversity_600k_hydra import environment,contracts as c


def test_installed_runtime_and_license_fingerprint_revalidation():
    value=environment.capture(source_hash="a"*64,technical=True)
    assert value["python"]["executable"]==os.path.abspath(sys.executable)
    assert value["weaver"]["version"]==importlib.metadata.version("weaver-core") and value["weaver"]["licenses"] and value["torch"]["licenses"]
    assert environment.verify(value,source_hash="a"*64,technical=True)==value
    tampered={k:v for k,v in value.items() if k not in ("contract","schema_version","content_hash","scope","parents",*c.FLAGS)}
    tampered["weaver"]=dict(value["weaver"],version="different")
    changed=c.artifact("ENVIRONMENT",parents=value["parents"],technical=True,**tampered)
    with pytest.raises(ValueError): environment.verify(changed,source_hash="a"*64,technical=True)
