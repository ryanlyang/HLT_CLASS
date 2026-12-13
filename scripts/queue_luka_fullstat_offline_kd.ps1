# Windows entry point. SSH prompts and Duo stay in the operator's terminal.
param(
    [ValidateSet('Preview','PublishAndQueue','Queue','Status','Results')]
    [string]$Mode = 'Preview',
    [string]$Commit = ''
)
$ErrorActionPreference = 'Stop'
$Project = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Files = @(
    'scripts/queue_luka_fullstat_offline_kd.ps1'
    'scripts/luka_fullstat_offline_kd.py'
    'scripts/launch_luka_fullstat_offline_kd.sh'
    'sbatch/run_luka_fullstat_offline_kd.sh'
    'tests/test_luka_fullstat_offline_kd.py'
    'docs/LUKA_FULLSTAT_OFFLINE_KD_OSCAR.md'
    'docs/plans/LUKA_FULLSTAT_OFFLINE_KD_PLAN.md'
    'docs/contracts/LUKA_FULLSTAT_OFFLINE_KD.md'
)
foreach ($Name in '__init__.py','contracts.py','registration.py','submission.py','training.py','worker.py','evaluation.py','reporting.py','donors.json') {
    $Files += "src/hlt_classification/luka_fullstat_offline_kd/$Name"
}

function Invoke-KdGit {
    & git -C $Project @args
    if ($LASTEXITCODE -ne 0) { throw "Git stopped on $($args[0]). Check its output before continuing." }
}

if ($Commit -and $Commit -cnotmatch '^[a-f0-9]{40}$') { throw 'Expected a full lowercase commit hash.' }
if ($Mode -eq 'PublishAndQueue') {
    if ($Commit) { throw 'Use Queue with an already pushed commit.' }
    if ((Invoke-KdGit branch --show-current) -ne 'main' -or
        (Invoke-KdGit remote get-url --push origin) -notmatch '^https://github\.com/ryanlyang/HLT_CLASS(\.git)?$') {
        throw 'Expected main on the original HLT_CLASS repository.'
    }
    foreach ($File in $Files) {
        if (-not (Test-Path -LiteralPath (Join-Path $Project $File) -PathType Leaf)) { throw "Missing $File" }
    }
    Invoke-KdGit fetch origin main
    if ((Invoke-KdGit rev-parse HEAD) -ne (Invoke-KdGit rev-parse origin/main)) {
        throw 'Local HEAD differs from origin/main. Check your history before publishing.'
    }
    if (Invoke-KdGit status --porcelain --untracked-files=all -- @Files) {
        Invoke-KdGit add -- @Files
        Invoke-KdGit diff --cached --check -- @Files
        Invoke-KdGit commit --only -m 'Compare pure OFFLINE auxiliary and main KD with locked test evaluation' -- @Files
        Invoke-KdGit push origin HEAD:main
    }
}
if ($Mode -in 'Queue','PublishAndQueue','Preview') {
    if (-not $Commit) { $Commit = Invoke-KdGit rev-parse HEAD }
    if ($Mode -ne 'Preview') { Invoke-KdGit cat-file -e "$Commit~0:scripts/launch_luka_fullstat_offline_kd.sh" }
    $Action = @'
checkquota
read -r -p 'Free unreserved HOME GiB rounded down (minimum 4): ' HOME_GIB </dev/tty
[[ "$HOME_GIB" =~ ^[0-9]+$ && "$HOME_GIB" -ge 4 ]] || { echo 'Insufficient HOME allowance'; exit 1; }
REPO="$BASE/source/HLT_Classification_balanced_ff22b20f"
PROJECT="$BASE/source/HLT_Classification_offline_kd_${COMMIT:0:8}"
git -C "$REPO" fetch origin main
git -C "$REPO" merge-base --is-ancestor "$COMMIT" origin/main
if [[ ! -e "$PROJECT" && ! -L "$PROJECT" ]]; then
    git -C "$REPO" worktree add --detach "$PROJECT" "$COMMIT"
fi
test "$(git -C "$PROJECT" rev-parse HEAD)" = "$COMMIT"
bash "$PROJECT/scripts/launch_luka_fullstat_offline_kd.sh" "$COMMIT" "$HOME_GIB" \
    --authorize AUTHORIZE_FULLSTAT_OFFLINE_KD_AND_LOCKED_TEST_V1
'@
} else {
    $Action = @'
shopt -s nullglob
roots=("$BASE"/checkpoints/luka_fullstat_offline_kd_"${COMMIT:0:8}"*_r1.launch)
[[ ${#roots[@]} -eq 1 ]] || { echo "Expected one KD launch, found ${#roots[@]}. Specify -Commit if needed."; exit 1; }
ROOT="${roots[0]%.launch}"
if [[ "$MODE" == Status ]]; then
    tail -n 20 "$ROOT.launch/launcher.log"
    squeue --me -o '%.18i %.40j %.2t %.10M %R' | awk 'NR==1 || /lukafskd_/'
    for log in "$ROOT"/*.out; do
        echo "$log"
        tail -n 2 "$log"
    done
    exit 0
fi
PROJECT="$(/usr/bin/python3 -I -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"]["project"])' "$ROOT/campaign_spec.json")"
RUNTIME="$BASE/environments/new_balanced_oscar_v1"
env -u PYTHONHOME -u LD_PRELOAD PYTHONPATH="$PROJECT/src" LD_LIBRARY_PATH="$RUNTIME/lib" \
    PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$RUNTIME/bin/python" -B -s "$PROJECT/scripts/luka_fullstat_offline_kd.py" results --root "$ROOT"
'@
}
$Command = "set -euo pipefail`nBASE=/oscar/home/rlyang/hlt_classification`nCOMMIT='$Commit'`nMODE=$Mode`n$Action`n"
if ($Mode -eq 'Preview') {
    Write-Output $Files
    Write-Output $Command
    return
}
$Payload = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Command.Replace("`r",'')))
& ssh -t -o ServerAliveInterval=30 -o ServerAliveCountMax=6 rlyang@ssh.ccv.brown.edu "printf %s '$Payload' | base64 -d | bash"
if ($LASTEXITCODE -ne 0) { throw 'The SSH session ended. Check Status before attempting another launch.' }
