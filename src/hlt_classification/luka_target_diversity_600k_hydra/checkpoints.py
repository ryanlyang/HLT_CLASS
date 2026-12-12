"""Completion-last epochs, authenticated restart and two-generation own retirement."""
from io import BytesIO
from pathlib import Path
import hashlib
import os
import torch

from hlt_classification.data.cache_contracts import atomic_publish_bytes
from . import contracts as c,artifacts as a,registry as r
from . import ram_store


def save(root,name,value,*,equivalent=None):
    payload = BytesIO(); torch.save(value,payload)
    path = a.confined(root,name); path.parent.mkdir(parents=True,exist_ok=True)
    if equivalent is not None and equivalent["sha256"]==hashlib.sha256(payload.getvalue()).hexdigest() and equivalent["bytes"]==payload.getbuffer().nbytes:
        original=a.authenticate(root,equivalent)
        if isinstance(original,ram_store.Payload):
            a.write_bytes(path,original.read_bytes())
            return a.reference(root,name)
        if not path.exists():
            try: os.link(original,path)
            except OSError: pass  # Filesystems may prohibit hard links; bytes remain identical.
        if path.exists():
            a.authenticate(root,dict(equivalent,path=name))
            if os.name=="posix":
                fd=os.open(path.parent,os.O_RDONLY)
                try: os.fsync(fd)
                finally: os.close(fd)
            return a.reference(root,name)
    a.write_bytes(path,payload.getvalue())
    a.sync_directory(path.parent)
    return a.reference(root,name)


def load(root,ref):
    # Never unpickle an unverified or foreign checkpoint.
    source=a.authenticate(root,ref)
    if isinstance(source,ram_store.Payload): source=BytesIO(source.read_bytes())
    return torch.load(source,map_location="cpu",weights_only=False)


class Store:
    def __init__(self, root, task, *, parents, technical=False, draws_per_epoch=c.DRAWS):
        r.cell(task)
        c.artifact("EPOCH",parents=parents,technical=technical)
        if (type(draws_per_epoch) is not int or draws_per_epoch < 1 or draws_per_epoch%64
                or (not technical and draws_per_epoch != c.DRAWS)):
            raise ValueError("Unregistered epoch draw budget")
        self.root,self.task,self.parents = Path(root),task,dict(parents)
        self.technical,self.draws_per_epoch = technical,draws_per_epoch

    def history(self, *, payloads=True):
        paths = sorted((self.root/"epochs").glob("*/epoch.json"))
        records = []; previous = None
        for epoch,path in enumerate(paths,1):
            expected = dict(self.parents)
            if previous is not None: expected["previous_epoch"] = previous
            v = c.validate(a.read(path.parent,"epoch.json"),"EPOCH",expected,technical=self.technical)
            if (v["task"] != self.task or v["epoch"] != epoch or not 1 <= epoch <= 20
                    or v["draws"] != epoch*self.draws_per_epoch or v["updates"] != epoch*((self.draws_per_epoch+127)//128)
                    or v["draws_per_epoch"] != self.draws_per_epoch or v["selected_snapshots_embedded"] is not True
                    or v["state"]["path"] != f"epochs/{epoch:02d}/state.pt"):
                raise ValueError("Epoch clock/identity/selection contract differs")
            records.append(v); previous = v["content_hash"]
        final=self._final_proof(records) if (self.root/"retired/final_restart.json").exists() else None
        for i,v in enumerate(records):
            path = a.confined(self.root,v["state"]["path"])
            if a.exists(self.root,v["state"]["path"]):
                if payloads: a.authenticate(self.root,v["state"])
            else:
                if final is not None and v["state"] in final["retired"]: continue
                receipt = c.validate(a.read(self.root,f"retired/{v['epoch']:02d}.json"),"RETENTION_RECEIPT",technical=self.technical)
                parent = receipt["newer_epoch"]
                if (receipt["task"] != self.task or receipt["retired"] != v["state"]
                        or receipt["action"] != "retire_obsolete_owned_full_restart_after_two_new_generations"
                        or not v["epoch"]+2 <= parent <= len(records)
                        or receipt["parents"] != dict(old_epoch=v["content_hash"],new_epoch=records[parent-1]["content_hash"])):
                    raise ValueError("Missing restart payload lacks valid own retirement lineage")
                plan = c.validate(a.read(self.root,f"retired/{v['epoch']:02d}_plan.json"),"RETENTION_PLAN",receipt["parents"],technical=self.technical)
                if plan["retired"] != v["state"] or plan["task"] != self.task:
                    raise ValueError("Restart retirement plan differs")
            if i >= len(records)-2 and not a.exists(self.root,v["state"]["path"]) and final is None:
                raise ValueError("The two latest committed restart generations must remain")
        return records

    def _final_proof(self,history):
        if not history: raise ValueError("Final restart retirement has no committed history")
        receipt=c.validate(a.read(self.root,"retired/final_restart.json"),"RETENTION_RECEIPT",technical=self.technical)
        fit=c.validate(a.read(self.root,"fit.json"),"FIT",technical=self.technical)
        task=c.validate(a.read(self.root,"retired/final_task.json"),"TASK",technical=self.technical)
        expected=dict(fit=fit["content_hash"],task=task["content_hash"],last_epoch=history[-1]["content_hash"])
        c.validate(receipt,"RETENTION_RECEIPT",expected,technical=self.technical)
        plan=c.validate(a.read(self.root,"retired/final_restart_plan.json"),"RETENTION_PLAN",expected,technical=self.technical)
        report=c.validate(a.read(self.root,fit["report"]["path"]),"TRAINING_REPORT",technical=self.technical)
        expected_report=dict(self.parents,**{f"epoch_{v['epoch']:02d}":v["content_hash"] for v in history})
        if report["parents"]!=expected_report or fit["parents"].get("training_report")!=report["content_hash"]:
            raise ValueError("Final retirement fit/report source lineage differs")
        if (not history or fit["task"]!=self.task or task.get("task")!=self.task or task.get("stage")!="published_and_verified"
                or task["parents"].get("fit")!=fit["content_hash"] or fit["epochs"]!=len(history)
                or fit["draws"]!=len(history)*self.draws_per_epoch or plan["retired"]!=receipt["retired"]
                or receipt["action"]!="retire_full_restart_only_after_complete_verified_publication"
                or any(ref not in [v["state"] for v in history] for ref in receipt["retired"])):
            raise ValueError("Completed-fit restart retirement lacks durable publication/dependency proof")
        for key in ("report","architecture","initialization"): a.authenticate(self.root,fit[key])
        for readout in fit["readouts"].values():
            for key in ("full_state","native_state","probabilities"):
                if key in readout: a.authenticate(self.root,readout[key])
        if fit["bank"] is not None: a.authenticate(self.root,fit["bank"])
        return receipt

    def retire_completed(self,task):
        """Keep scientific outputs; retire only owned full optimizer/restart states."""
        history=self.history()
        if not history: raise ValueError("Cannot retire an untrained fit")
        fit=c.validate(a.read(self.root,"fit.json"),"FIT",technical=self.technical)
        c.validate(task,"TASK",technical=self.technical)
        if task.get("stage")!="published_and_verified" or task.get("task")!=self.task or task["parents"].get("fit")!=fit["content_hash"]:
            raise PermissionError("Restart retirement requires the completed verified task receipt")
        a.publish(self.root,"retired/final_task.json",task)
        parents=dict(fit=fit["content_hash"],task=task["content_hash"],last_epoch=history[-1]["content_hash"])
        receipt_path=self.root/"retired/final_restart.json"
        if receipt_path.exists(): receipt=self._final_proof(history)
        else:
            refs=[v["state"] for v in history if a.exists(self.root,v["state"]["path"])]
            action="retire_full_restart_only_after_complete_verified_publication"
            a.publish(self.root,"retired/final_restart_plan.json",c.artifact("RETENTION_PLAN",parents=parents,
                technical=self.technical,task=self.task,retired=refs,action=action))
            receipt=c.artifact("RETENTION_RECEIPT",parents=parents,technical=self.technical,task=self.task,retired=refs,action=action)
            a.publish(self.root,"retired/final_restart.json",receipt)
            self._final_proof(history)  # Durable retained outputs precede exact unlink.
        for ref in receipt["retired"]:
            path=a.confined(self.root,ref["path"])
            if a.exists(self.root,ref["path"]): a.authenticate(self.root,ref).unlink()
        self.history()
        return receipt

    def commit(self, epoch, state, row, *, job_id):
        if type(epoch) is not int or not 1 <= epoch <= 20:
            raise ValueError("Invalid epoch")
        previous = self.history()
        if epoch != len(previous)+1: raise ValueError("Epoch commit must extend a contiguous history")
        kernel = state["kernel"]
        if (kernel["task"] != self.task or kernel["technical"] is not self.technical
                or kernel["draws_per_epoch"] != self.draws_per_epoch or kernel["draws"] != epoch*self.draws_per_epoch
                or kernel["updates"] != epoch*((self.draws_per_epoch+127)//128)
                or "RAW" not in state["selected"]):
            raise ValueError("Restart payload clock/selection differs")
        for name,selection in state["selected"].items():
            if name not in ("RAW","EMA05") or not 1 <= selection["epoch"] <= epoch or not selection["state"]:
                raise ValueError("Selected weights must be embedded before restart retirement")
        if type(job_id) is not int or job_id < (0 if self.technical else 1):
            raise ValueError("Epoch needs its exact accepted job identity")
        folder = self.root/"epochs"/f"{epoch:02d}"
        if folder.exists(): self._preserve_incomplete(folder,epoch,job_id)
        folder.mkdir(parents=True,exist_ok=False)
        intent=c.artifact("RETENTION_PLAN",parents=self.parents,technical=self.technical,
            task=self.task,epoch=epoch,job_id=job_id,action="owned_epoch_publication_intent")
        a.publish(folder,"epoch_intent.json",intent)
        ref = save(self.root,f"epochs/{epoch:02d}/state.pt",state)
        parents = dict(self.parents)
        if previous: parents["previous_epoch"] = previous[-1]["content_hash"]
        v = c.artifact("EPOCH",parents=parents,technical=self.technical,task=self.task,epoch=epoch,
            draws=kernel["draws"],updates=kernel["updates"],draws_per_epoch=self.draws_per_epoch,
            job_id=job_id,state=ref,row=row,selected_snapshots_embedded=True)
        a.publish(folder,"epoch.json",v)
        self.compact()
        return v

    def _preserve_incomplete(self,folder,epoch,new_job_id):
        """A new explicit attempt preserves an authenticated interrupted generation."""
        if (folder/"epoch.json").exists() or not (folder/"epoch_intent.json").exists():
            raise FileExistsError("Existing epoch is complete or lacks authenticated ownership")
        intent=c.validate(a.read(folder,"epoch_intent.json"),"RETENTION_PLAN",self.parents,technical=self.technical)
        if (intent.get("task")!=self.task or intent.get("epoch")!=epoch
                or intent.get("action")!="owned_epoch_publication_intent" or intent.get("job_id")==new_job_id):
            raise FileExistsError("Interrupted epoch requires a new exact accepted attempt")
        names=sorted({p.name for p in folder.iterdir()}|ram_store.names(folder))
        if any(name not in ("epoch_intent.json","state.pt") for name in names) or any(p.is_symlink() or not p.is_file() for p in folder.iterdir()):
            raise ValueError("Incomplete epoch contains undeclared or symbolic payloads")
        refs={name:a.reference(folder,name) for name in names}
        relative=f"interrupted_epochs/{epoch:02d}/{intent['content_hash']}"
        destination=a.confined(self.root,relative+"/payload")
        plan=c.artifact("RETENTION_PLAN",parents=dict(intent=intent["content_hash"]),technical=self.technical,
            task=self.task,epoch=epoch,old_job_id=intent["job_id"],new_job_id=new_job_id,payloads=refs,
            action="preserve_owned_incomplete_epoch_for_explicit_new_attempt")
        a.publish(self.root,relative+"/plan.json",plan)
        checked=a.confined(self.root,f"epochs/{epoch:02d}")
        if checked!=folder.resolve() or destination.exists(): raise ValueError("Interrupted generation destination is not fresh")
        a.rename_directory(checked,destination)
        for ref in refs.values(): a.authenticate(destination,ref)
        a.publish(self.root,relative+"/receipt.json",c.artifact("RETENTION_RECEIPT",parents=dict(plan=plan["content_hash"]),
            technical=self.technical,task=self.task,epoch=epoch,action="preserved_incomplete_epoch_no_deletion",payloads=refs))

    def compact(self):
        history = self.history()
        if len(history)<3: return
        newest = history[-1]
        for old in history[:-2]:
            path = a.confined(self.root,old["state"]["path"])
            if not a.exists(self.root,old["state"]["path"]): continue
            parents = dict(old_epoch=old["content_hash"],new_epoch=newest["content_hash"])
            plan_name = f"retired/{old['epoch']:02d}_plan.json"
            receipt_name = f"retired/{old['epoch']:02d}.json"
            plan_path = a.confined(self.root,plan_name)
            if plan_path.exists():
                # Continue an interrupted own retirement using its original
                # newer committed generation, never rewrite its immutable plan.
                plan = c.validate(a.read(self.root,plan_name),"RETENTION_PLAN",technical=self.technical)
                newer = next((v for v in history if v["content_hash"] == plan["parents"]["new_epoch"]),None)
                if (plan["task"] != self.task or plan["retired"] != old["state"] or newer is None
                        or newer["epoch"] < old["epoch"]+2 or plan["parents"]["old_epoch"] != old["content_hash"]):
                    raise ValueError("Interrupted retirement lineage differs")
                parents = plan["parents"]; newer_epoch = newer["epoch"]
            else:
                a.publish(self.root,plan_name,c.artifact("RETENTION_PLAN",parents=parents,technical=self.technical,
                    task=self.task,retired=old["state"],retained=[v["content_hash"] for v in history[-2:]],
                    action="retire_obsolete_owned_full_restart_after_two_new_generations"))
                newer_epoch = newest["epoch"]
            # Receipt is durable before deletion. If interruption leaves both
            # receipt and old payload, the next compact authenticates then unlinks.
            receipt = c.artifact("RETENTION_RECEIPT",parents=parents,technical=self.technical,task=self.task,
                retired=old["state"],newer_epoch=newer_epoch,
                action="retire_obsolete_owned_full_restart_after_two_new_generations")
            a.publish(self.root,receipt_name,receipt)
            a.authenticate(self.root,old["state"]).unlink()

    def restore(self):
        history = self.history()
        if (self.root/"retired/final_restart.json").exists():
            raise PermissionError("Completed verified fit retained its scientific outputs; full training restart was explicitly retired")
        if not history: return None
        state = load(self.root,history[-1]["state"])
        kernel = state["kernel"]
        if kernel["task"] != self.task or kernel["draws"] != history[-1]["draws"] or kernel["updates"] != history[-1]["updates"]:
            raise ValueError("Restart metadata/payload clock differs")
        return state
