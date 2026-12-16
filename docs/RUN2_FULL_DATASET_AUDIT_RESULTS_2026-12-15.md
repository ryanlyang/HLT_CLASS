# Run 2 full-source audit results — 15 December 2026

The operator provided the final `results.txt` from recovery job10636786.
Slurm reported COMPLETED, exit0:0, elapsed3m38s. The saved submission binds
source release `5d9ded1048ffd90368e3439a61665f60ac09c6dc9c2184f51c0e1a1487c1f7fd`
and spec `69bc7f5d4644ee24b87fd911b94cc00e930304a0e4be9d9352392bd423f20704`.

The output root is
`/oscar/home/rlyang/hlt_classification/reports/run2_extrafeatures_audit_5d9ded1048ff_r1`.

## Observed summary

| Quantity | Count |
|---|---:|
| ROOT files passed | 30/30 |
| Raw rows | 8,081,321 |
| HLT-matched nonempty rows with built inputs | 8,079,932 |
| Raw rows without built inputs, by subtraction | 1,389 |
| Six-class candidate rows | 7,507,526 |
| Other recognized classes among built rows | 572,406 |
| Unknown raw codes | None |

The complete technical scan is true and its native input contract is
`RUN2_EXTRA_FEATURES_INPUTS/v3`.

| Candidate class | Input-valid matched rows |
|---|---:|
| QCD | 6,349,444 |
| X_bb | 229,586 |
| X_cc | 229,949 |
| X_ss | 229,550 |
| X_qq | 230,083 |
| X_gg | 238,914 |
| Total | 7,507,526 |

The five signal classes total1,158,082 candidates. QCD makes up84.5744% of
the six-class candidate population. These are natural source counts under
the declared provisional raw-code interpretation, before any class sampling,
pT selection or split construction. QCD in Higgs-production files is included
in this diagnostic candidate count; no later source-selection policy is
silently implied.

## Scope and next step

The counts establish successful technical audit of the source under the
adopted v3 inputs. The [recovery record](RUN2_SIGNED_SV_MASS_AUDIT_RECOVERY.md)
explains the signed SV mass and why positive-mass v2 file checks can be reused
under an explicit equivalence proof. The source ROOT files and original v2
audit remain intact.

The user-provided summary was read back and its arithmetic checked locally.
The complete `report.json` has not been independently retrieved here, so its
exact reuse count, negative-mass count, pT occupancy and report content hash
are not asserted. The summary does not separate unmatched from empty
collections within the1,389 unbuilt rows.

The audit performed no model inference, training, class resampling, pT cut
or train/validation/test membership assignment. Exact producer semantics and
event independence remain unverified. It is not a production training release.
Next freeze the intended six-class source selection, split sizes/membership
and equal-class TRAIN sampler, then validate the five-fit campaign workers.

