#!/usr/bin/env python3
"""TD600K command surface; scientific release remains separately authorized."""
import argparse
import json
from pathlib import Path
import sys

# -I deliberately ignores PYTHONPATH and the script directory. Use this exact
# checkout's absolute source; workers subsequently authenticate its full bytes.
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/"src"))


def main(argv=None):
    from hlt_classification.luka_target_diversity_600k_hydra import registry,planning
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    commands.add_parser("registry")
    site=commands.add_parser("site-inventory");site.add_argument("--memory-mib",type=int,default=196608)
    describe = commands.add_parser("describe"); describe.add_argument("task",choices=registry.fits())
    dry = commands.add_parser("dry-run"); dry.add_argument("--root")
    for name in ("progress","results","verify"):
        p = commands.add_parser(name); p.add_argument("--root",required=True)
    resume = commands.add_parser("resume-plan"); resume.add_argument("task",choices=registry.fits()+("release","report")); resume.add_argument("--root",required=True); resume.add_argument("--exact-accounting",action="store_true")
    setup = commands.add_parser("setup"); setup.add_argument("--root",required=True); setup.add_argument("--dataset",required=True); setup.add_argument("--original-population",required=True); setup.add_argument("--development",action="store_true"); setup.add_argument("--prepare-with-available-gib",type=float)
    setup.add_argument("--working-root")
    bind=commands.add_parser("bind-source"); bind.add_argument("--root",required=True); bind.add_argument("--development",action="store_true")
    preflight=commands.add_parser("runtime-preflight"); preflight.add_argument("--root",required=True); preflight.add_argument("--development",action="store_true")
    for name in ("technical-setup","storage-probe","qualification-progress","qualify-all","admission-plan","qualify-mechanics"):
        p=commands.add_parser(name); p.add_argument("--root",required=True)
        if name=="qualify-mechanics":
            from hlt_classification.luka_target_diversity_600k_hydra.contracts import MECHANICS_TASKS
            p.add_argument("--task",choices=MECHANICS_TASKS,default="all")
    admit=commands.add_parser("admit"); admit.add_argument("--root",required=True); admit.add_argument("--quota-evidence",required=True)
    qualify=commands.add_parser("qualify"); qualify.add_argument("--root",required=True); qualify.add_argument("--task",required=True,choices=registry.fits()+("core","helpers"))
    campaign=commands.add_parser("qualify-campaign"); campaign.add_argument("--root",required=True); campaign.add_argument("--dataset",required=True); campaign.add_argument("--original-population",required=True); campaign.add_argument("--working-root",required=True); campaign.add_argument("--prepare-with-ram-gib",required=True,type=float)
    submit=commands.add_parser("submit"); submit.add_argument("--root",required=True); submit.add_argument("--authorization",required=True)
    retry=commands.add_parser("resume"); retry.add_argument("--root",required=True); retry.add_argument("--task",required=True,choices=registry.fits()+("release","report")); retry.add_argument("--plan",required=True)
    reconcile=commands.add_parser("reconcile"); reconcile.add_argument("--root",required=True); reconcile.add_argument("--task",required=True,choices=registry.fits()+("release","report")); reconcile.add_argument("--attempt",type=int,required=True); reconcile.add_argument("--job-id",type=int,required=True)
    uncertainty=commands.add_parser("uncertainty"); uncertainty.add_argument("--root",required=True); uncertainty.add_argument("--task",required=True,choices=registry.fits()); uncertainty.add_argument("--readout",choices=("RAW","EMA05"),default="RAW"); uncertainty.add_argument("--rejections",action="store_true")
    fit=commands.add_parser("worker-fit"); fit.add_argument("--root",required=True); fit.add_argument("--task",required=True,choices=registry.fits()); fit.add_argument("--attempt",type=int,required=True)
    for name in ("worker-release","worker-report"):
        p=commands.add_parser(name); p.add_argument("--root",required=True); p.add_argument("--attempt",type=int,required=True)
    args = parser.parse_args(argv)
    if args.command == "registry": value = registry.registry()
    elif args.command == "site-inventory":
        from hlt_classification.luka_target_diversity_600k_hydra import resources
        value=resources.site_inventory(memory_mib=args.memory_mib)
    elif args.command == "describe": value = planning.describe(args.task)
    elif args.command == "dry-run":
        if args.root:
            from hlt_classification.luka_target_diversity_600k_hydra import artifacts,execution,submission
            spec,values=execution.load(args.root)
            value=submission.validate_plan(artifacts.read(args.root,"command_plan.json"),spec,values["resources"])
        else: value = planning.dry_run()
    elif args.command == "resume-plan":
        if args.exact_accounting:
            from hlt_classification.luka_target_diversity_600k_hydra import recovery
            value=recovery.plan(args.root,args.task)
        else: value = planning.resume_plan(args.root,args.task)
    elif args.command == "progress": value=planning.progress(args.root)
    elif args.command == "results":
        from hlt_classification.luka_target_diversity_600k_hydra import reporting
        value=reporting.results(args.root)
    elif args.command == "storage-probe":
        from hlt_classification.luka_target_diversity_600k_hydra import resources
        value=resources.probe_storage(args.root)
    elif args.command == "qualification-progress":
        from hlt_classification.luka_target_diversity_600k_hydra import qualification_report
        value=qualification_report.progress(args.root)
    elif args.command == "uncertainty":
        from hlt_classification.luka_target_diversity_600k_hydra import uncertainty
        value=uncertainty.report(args.root,args.task,readout=args.readout,rejections=args.rejections)
    elif args.command in ("admission-plan","admit"):
        from hlt_classification.luka_target_diversity_600k_hydra import admission
        value=admission.candidate(args.root) if args.command=="admission-plan" else admission.admit(args.root,PROJECT,args.quota_evidence)
    elif args.command == "submit":
        from hlt_classification.luka_target_diversity_600k_hydra import registration
        value=registration.authorize_release(args.root,args.authorization)
    elif args.command in ("resume","reconcile"):
        from hlt_classification.luka_target_diversity_600k_hydra import registration
        value=registration.resume(args.root,args.task,args.plan) if args.command=="resume" else registration.reconcile(args.root,args.task,args.attempt,args.job_id)
    else:
        from hlt_classification.luka_target_diversity_600k_hydra import workers,artifacts,contracts
        if args.command == "setup": value=workers.setup(args.root,project=PROJECT,dataset=args.dataset,original_population=args.original_population,development=args.development,
            preparation_available_bytes=None if args.prepare_with_available_gib is None else int(args.prepare_with_available_gib*1024**3),working_root=args.working_root)
        elif args.command == "bind-source": value=workers.bind_source(args.root,PROJECT,development=args.development)
        elif args.command == "runtime-preflight": value=workers.runtime_preflight(args.root,PROJECT,development=args.development)
        elif args.command == "technical-setup": value=workers.technical_setup(args.root)
        elif args.command == "qualify-mechanics": value=workers.qualify_mechanics(args.root,project=PROJECT,task=args.task)
        elif args.command == "qualify": value=workers.qualify(args.root,args.task)
        elif args.command == "qualify-all": value=workers.qualify_all(args.root)
        elif args.command == "qualify-campaign": value=workers.qualification_campaign(args.root,project=PROJECT,dataset=args.dataset,
            original_population=args.original_population,working_root=args.working_root,ram_bytes=int(args.prepare_with_ram_gib*1024**3))
        elif args.command == "verify": value=workers.verify(args.root)
        elif args.command == "worker-fit": value=workers.fit(args.root,args.task,args.attempt)
        elif args.command == "worker-report": value=workers.report(args.root,args.attempt)
        elif args.command == "worker-release":
            grant=contracts.validate(artifacts.read(args.root,"control/authorization.json"),"SUBMISSION_CLAIM")
            value=workers.release(args.root,args.attempt,grant["authorization"])
        else: parser.error("Unknown command")
    print(json.dumps(value,sort_keys=True,indent=2,allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
