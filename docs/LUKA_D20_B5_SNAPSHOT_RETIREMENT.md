# Retire the approved32 B5 diagnostic snapshots

The operator measured32 single-link full training states totaling4.007 GiB and
approved retiring them on2026-12-15. The [exact contract](contracts/LUKA_D20_B5_SNAPSHOT_RETIREMENT.md)
lists every task/job/epoch. Selected native models, predictions, reports and
TD6 dependencies are preserved; full-state diagnostics at these epochs are lost.

The current workspace inventory is approximately26 GiB dataset,6.1 GiB runtime,
13 GiB old/current runs and about1 GiB other source/history/metadata. Dataset
plus runtime alone needs roughly32 GiB. The current TD6 qualification's50 MiB
does not describe future scientific checkpoint/prediction storage. After this
4.007-GiB retirement, about8-9 GiB of old run outputs remain; further removal
requires choosing which old research payloads to retire or archive. The original
294-MiB `balanced_reco_600k_dc5920f0_r1/population` remains a TD6 dependency.
No other cleanup is part of this operation.

The helper is published on a separate branch so the active TD6 checkout and
the existing qualification branch remain unchanged. Only the hash-verified
script is extracted; no extra full source checkout is needed. From the authenticated
Hydra terminal, use the exact pushed40-character helper commit supplied with
the implementation handoff:

```bash
bash <<'BASH'
set -euo pipefail
klist -s || kinit rlyang </dev/tty
BASE=/cs/home/rlyang/hlt_u100_pairs
REPO="$BASE/code_65952ed3"
COMMIT=REPLACE_WITH_EXACT_RETIREMENT_COMMIT
HELPER_SHA=1a96552703b58c83862a93eca12828bc1e2bb65456c04aba8da5d2f2805c3182
[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]]
[[ "$HELPER_SHA" =~ ^[0-9a-f]{64}$ ]]
git -C "$REPO" fetch origin refs/heads/codex/d20-b5-retirement
[[ "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$COMMIT" ]]
[[ -d "$BASE/retired_campaigns" && ! -L "$BASE/retired_campaigns" ]]
HELPER_DIR="$BASE/retired_campaigns/helpers"
mkdir -p "$HELPER_DIR"
[[ -d "$HELPER_DIR" && ! -L "$HELPER_DIR" ]]
HELPER="$HELPER_DIR/b5_snapshots_${COMMIT:0:8}.py"
if [[ ! -e "$HELPER" && ! -L "$HELPER" ]]; then
    (set -o noclobber; git -C "$REPO" show "$COMMIT:scripts/retire_luka_d20_b5_snapshots.py" > "$HELPER")
fi
[[ -f "$HELPER" && ! -L "$HELPER" ]]
printf '%s  %s\n' "$HELPER_SHA" "$HELPER" | sha256sum --check --status
PYTHON="$BASE/environment_pair_hydra_v1/venv/bin/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
LIBRARY_DIR="$("$PYTHON" -I -B -c 'import sys; print(sys.base_prefix + "/lib")')"
export LD_LIBRARY_PATH="$LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$PYTHON" -I -u -B "$HELPER" \
    --apply --authorization RETIRE_EXACT_32_B5_DIAGNOSTIC_STATES_V1
du -sh "$BASE" "$BASE/runs/d20_replay600k_c4889444_r1"
df -h "$BASE"
BASH
```

Omit the apply/authorization arguments for a read-only preview. Apply validates
the original metadata and hashes roughly4 GiB of states before unlinking;
it hashes each again immediately before deletion. This may take minutes on
shared storage. Progress prints at selected-output and snapshot boundaries.
The retained proof is `retired_campaigns/d20_replay_b5_diagnostic_states_v1/complete.json`.

If interrupted, rerun the same exact helper and arguments: durable per-file
intents distinguish authorized missing snapshots from unknown loss. Stop and
inspect an explicit refusal; do not delete journals, change original epoch
metadata or broaden targets. No job is submitted or canceled by this block.

Local evidence: baseline checkpoint tests2 passed in5.90s; final retirement
tests14 passed and1 skipped in68.53s. Windows prohibited creating the skipped
symlink. Real tiny-file tests cover exact scope, unchanged selected outputs and
dataset/population sentinels, missing/corrupt files, hard links, scheduler
refusal, corrupt journals and interruption between unlink and completion.
Bash syntax and local document links passed. Linux locking, real NFS behavior
and actual reclaimed space remain unverified until the operator runs it.
