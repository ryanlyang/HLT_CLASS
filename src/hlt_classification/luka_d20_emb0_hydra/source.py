"""Exact pushed source with a small authenticated scientific import closure."""
from pathlib import Path
import re
import subprocess
from hlt_classification.data.cache_contracts import load_json,sha256_file,with_content_hash

REQUIRED=('scripts/luka_d20_emb0_hydra.py','scripts/launch_luka_d20_emb0_hydra.sh',
    'scripts/queue_luka_d20_emb0_hydra.sh','sbatch/run_luka_d20_emb0_hydra.sh',
    'sbatch/luka_d20_emb0_hydra_common.sh','tests/test_luka_d20_emb0_hydra.py',
    'docs/plans/LUKA_D20_EMB0_HYDRA_PLAN.md','docs/contracts/LUKA_D20_EMB0_HYDRA.md',
    'docs/LUKA_D20_EMB0_HYDRA_RUNBOOK.md','docs/LUKA_D20_EMB0_HYDRA_VALIDATION.md')

def capture(project,commit):
    project=Path(project).resolve(strict=True)
    if Path(__file__).resolve()!=project/'src/hlt_classification/luka_d20_emb0_hydra/source.py':
        raise ValueError('Import outside owned pinned worktree')
    if not re.fullmatch('[0-9a-f]{40}',commit):raise ValueError('Exact pushed commit required')
    def git(*args):return subprocess.check_output(['git','-C',str(project),*args],text=True).strip()
    if git('rev-parse','HEAD')!=commit:raise ValueError('Source commit differs')
    subprocess.run(['git','-C',str(project),'diff-index','--quiet','HEAD','--'],check=True)
    subprocess.run(['git','-C',str(project),'merge-base','--is-ancestor',commit,'origin/main'],check=True)
    tracked=set(git('ls-files').splitlines())
    pins=load_json(Path(__file__).with_name('donors.json'))
    required=set(REQUIRED)|set(pins['runtime_files'])
    required|={p.relative_to(project).as_posix() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}
    if not required<=tracked:raise ValueError('Commit all follow-up files before deployment')
    for name,digest in pins['runtime_files'].items():
        if sha256_file(project/name)!=digest:raise ValueError('Frozen shared scientific dependency differs: '+name)
    files={name:sha256_file(project/name) for name in sorted(required)}
    return with_content_hash(dict(contract='LUKA_D20_EMB0_HYDRA_SOURCE/v1',schema_version=1,
        commit=commit,files=files,clean_tracked_worktree=True,pushed_origin_main=True))
