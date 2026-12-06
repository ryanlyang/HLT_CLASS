"""Exact pushed diagnostic source and pinned reusable dependency bytes."""
from pathlib import Path
import re
import subprocess
from hlt_classification.data.cache_contracts import load_json,sha256_file
from . import contracts as c

REQUIRED=('configs/operations/balanced_reco_dc5920f0_normalization.json','scripts/luka_d20_followup_hydra.py','scripts/launch_luka_d20_followup_hydra.sh',
    'sbatch/run_luka_d20_followup_hydra.sh','sbatch/luka_d20_followup_hydra_common.sh',
    'tests/test_luka_d20_followup_hydra.py','docs/plans/LUKA_D20_600K_STRENGTH_TIMING_NORMALIZATION_PROPOSAL.md',
    'docs/contracts/LUKA_D20_600K_FOLLOWUP.md','docs/LUKA_D20_600K_FOLLOWUP_RUNBOOK.md',
    'docs/LUKA_D20_600K_FOLLOWUP_VALIDATION.md')


def capture(project,commit):
    project=Path(project).resolve(strict=True)
    if Path(__file__).resolve()!=project/'src/hlt_classification/luka_d20_followup_hydra/source.py':
        raise ValueError('Import outside owned worktree')
    if not re.fullmatch('[0-9a-f]{40}',commit):raise ValueError('Exact pushed commit required')
    def git(*args):return subprocess.check_output(['git','-C',str(project),*args],text=True).strip()
    if git('rev-parse','HEAD')!=commit:raise ValueError('Source commit differs')
    subprocess.run(['git','-C',str(project),'diff-index','--quiet','HEAD','--'],check=True)
    subprocess.run(['git','-C',str(project),'merge-base','--is-ancestor',commit,'origin/main'],check=True)
    if git('ls-files','--others','--exclude-standard','--','src','scripts','sbatch','configs'):
        raise ValueError('Untracked files in replay import/execution roots')
    pins=load_json(Path(__file__).with_name('donors.json'))
    own={p.relative_to(project).as_posix() for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.json')}
    required=set(REQUIRED)|set(pins['runtime_files'])|own
    if not required<=set(git('ls-files').splitlines()):raise ValueError('Commit all diagnostic files before deployment')
    for name,digest in pins['runtime_files'].items():
        if sha256_file(project/name)!=digest:raise ValueError('Frozen reusable dependency differs: '+name)
    return c.artifact('SOURCE',commit=commit,files={n:sha256_file(project/n) for n in sorted(required)},
        clean_tracked_worktree=True,pushed_origin_main=True)
