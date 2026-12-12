import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from hlt_classification.luka_target_diversity_600k_hydra import planning,source


def test_readonly_dag_empty_results_and_resume(tmp_path):
    root=tmp_path/"absent"
    plan=planning.dry_run()
    assert plan["scientific_fits"]==122 and len(plan["nodes"])==122
    assert not plan["execution_admitted"] and not plan["source_bound"]
    assert len(planning.progress(root)["rows"])==122
    assert all(row["status"]=="pending" for row in planning.progress(root)["rows"])
    assert not planning.resume_plan(root,"B03_s10")["admissible"]
    assert not root.exists()
    for node in plan["nodes"]:
        assert node["dependency_type"]=="afterok"
    node=next(n for n in plan["nodes"] if n["task"]=="B01_s11")
    assert node["dependencies"]==["teacher_U100_s10"]


def test_source_snapshot_tampering_and_no_uncommitted_production(tmp_path):
    project=tmp_path/"project"
    package=project/"src/hlt_classification/luka_target_diversity_600k_hydra"
    package.mkdir(parents=True)
    (package/"__init__.py").write_bytes(b'"""fixture"""\n')
    (package/"registry.json").write_bytes(b"{}\n")
    (project/"pyproject.toml").write_bytes(b"# fixture\n")
    subprocess.run(["git","init","-q",str(project)],check=True)
    # HEAD is deliberately required even for development provenance.
    subprocess.run(["git","-C",str(project),"add","."],check=True)
    subprocess.run(["git","-C",str(project),"-c","user.name=TD600K tests","-c","user.email=tests@invalid","commit","-qm","fixture"],check=True)
    v=source.snapshot(project)
    source.verify(project,v)
    (package/"__init__.py").write_text('"""changed"""\n')
    with pytest.raises(ValueError): source.verify(project,v)
    with pytest.raises(ValueError): source.snapshot(project)
    technical=source.snapshot(project,development=True)
    assert not technical["committed_exactly"]


def test_cli_registry_and_dryrun_do_not_import_torch_or_submit(tmp_path):
    project=Path(__file__).resolve().parents[1]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(project/"src"))
    code="import runpy,sys; sys.argv=['cli','dry-run']; runpy.run_path('scripts/luka_target_diversity_600k_hydra.py',run_name='__main__'); assert 'torch' not in sys.modules"
    result=subprocess.run([sys.executable,"-B","-c",code],cwd=project,env=env,capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)["scientific_fits"]==122
