"""Task-scoped frozen target gather; aliases share bytes, never learned axes."""
import numpy as np
import torch

from . import registry as r


class Targets:
    def __init__(self, task, banks, *, device="cpu"):
        self.definition = r.cell(task)
        if set(banks) != set(r.required_banks(task)):
            raise PermissionError("Target inventory differs from the registered task")
        for name,bank in banks.items():
            if bank.manifest["bank"] != name: raise ValueError("Bank producer alias differs")
        self.banks,self.device = banks,device

    def gather(self,indices):
        row = self.definition
        if row["role"] != "student": raise PermissionError("Teacher incoming logits are a separate capability")
        base = row["base"]
        needed = [] if base == "CE" else ["U"] if base == "W5" else ["U","C","F"]
        needed += [g["target"] for g in row["groups"]]
        result,loaded = {},{}
        for name in needed:
            producer = r.resolve_bank(name)
            if producer not in loaded:
                loaded[producer] = {slot:torch.as_tensor(x,device=self.device) for slot,x in self.banks[producer].gather(indices).items()}
            raw = loaded[producer]
            result[name] = {slot:raw["global"] for slot,_ in r.slots(name)} if name in ("O_REPEAT_POOL","O_REPEAT_QUERY") else raw
        return result

    def incoming_logits(self,indices):
        row = self.definition
        if row["role"] != "teacher" or row.get("bank") != "U":
            raise PermissionError("Only U100 can consume incoming teacher logits")
        return torch.as_tensor(self.banks["O"].gather_logits(indices),device=self.device)
