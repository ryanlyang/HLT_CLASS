"""Measured compact admission, without scientific submission or dataset changes."""
import math
from pathlib import Path
import uuid

from . import artifacts as a,contracts as c,registry as r,resources,qualification_report,execution,registration


def candidate(root):
    root=Path(root)
    source=execution.control(root,"source")
    environment=execution.control(root,"environment")
    inputs=execution.control(root,"inputs")
    receipts,_=qualification_report.coverage(root,source_hash=source["content_hash"],environment_hash=environment["content_hash"])
    profiles=qualification_report.scientific_resources(root,source_hash=source["content_hash"],environment_hash=environment["content_hash"],inputs_hash=inputs["content_hash"])
    preparation=a.read(root,"control/preparation_inventory.json")
    largest=max(qualification_report.mapped_upper_bound(root,task,inputs) for task in r.fits())
    largest_bank=max(r.design()["bank_coordinates"].values())*c.COUNTS["train"]*4
    working=max(preparation["preparation_bytes"],largest+2*largest_bank+1024**3)
    forecast=qualification_report.storage_forecast(root,source_hash=source["content_hash"],environment_hash=environment["content_hash"],working_bytes=working)
    return c.artifact("TECHNICAL_RECEIPT",technical=True,parents=dict(source=source["content_hash"],environment=environment["content_hash"],
        qualification=execution.control(root,"qualification_proof")["content_hash"]),
        stage="measured_admission_candidate",resources=profiles,storage_forecast=forecast,
        measured_site_inventory=receipts["helpers"]["site_inventory"],scientific_submission=False,
        source_bound=True,execution_admitted=False,quota_evidence_required=True)


def admit(root,project,quota_evidence):
    root=Path(root).resolve()
    proposed=candidate(root)
    # Preserve measurements before rejecting any memory, time or disk request.
    attempt=uuid.uuid4().hex
    a.publish(root,f"admission_attempts/{attempt}/candidate.json",proposed)
    profile=proposed["resources"]
    execution.validate_resources(profile)
    evidence=a.read(Path(quota_evidence).resolve().parent,Path(quota_evidence).name)
    if (evidence.get("contract")!="TD600K_OPERATOR_STORAGE_ALLOCATION/v1" or evidence.get("confirmed") is not True
            or not isinstance(evidence.get("root"),str) or not Path(evidence["root"]).is_absolute()
            or Path(evidence["root"]).resolve()!=root or type(evidence.get("available_bytes")) is not int
            or evidence["available_bytes"]<=0 or not evidence.get("evidence")):
        raise ValueError("Storage admission requires a confirmed available allocation bound to this exact persistent root")
    probe=resources.probe_storage(root)
    available=min(probe["free_bytes"],evidence["available_bytes"])
    forecast=proposed["storage_forecast"]
    workspace=execution.control(root,"workspace")
    memory=min(value["memory_mib"] for value in profile["profiles"].values())*1024**2
    if forecast["working_estimated_peak_bytes"]>.75*memory:
        raise MemoryError("Process-owned working payload upper bound exceeds the reserved RAM payload budget")
    a.publish(root,"control/storage_allocation_evidence.json",evidence)
    storage=c.artifact("STORAGE",parents=dict(resources=profile["content_hash"],
        allocation_evidence=a.reference(root,"control/storage_allocation_evidence.json")["sha256"]),
        root=str(root),working_root=workspace["working_root"],target_policy="reconstructable",
        shared_persistent=True,quota_verified=True,quota_verification_method="operator_confirmed_available_allocation_plus_fresh_filesystem_probe",
        quota_evidence=evidence,quota_available_bytes=evidence["available_bytes"],free_bytes=probe["free_bytes"],
        writable_probe_verified=probe["writable_probe_verified"],headroom_bytes=max(1024**3,math.ceil(.05*available)),
        inventory=forecast["inventory"],estimated_peak_bytes=forecast["estimated_peak_bytes"],
        working_estimated_peak_bytes=forecast["working_estimated_peak_bytes"],working_backend="process_owned_ram/v1",
        working_storage_charged_to_allocated_ram=True,scheduler_capacity_bound=forecast["scheduler_capacity_bound"],
        no_dataset_deletion=True,compression_savings_assumed=False)
    execution.validate_storage(storage)
    a.publish(root,"control/resources.json",profile)
    a.publish(root,"control/storage.json",storage)
    values={name:execution.control(root,name,"POPULATION_BINDING" if name=="population" else None)
            for name in execution.CONTROL if name!="acceptance"}
    qualification_report.acceptance(root,values)
    return registration.admit(root,project)
