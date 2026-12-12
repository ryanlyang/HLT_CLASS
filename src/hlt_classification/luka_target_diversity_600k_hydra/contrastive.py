"""Six-class instance matching, independent reference and stable batched mining.

The historical eleven-class sampler is deliberately not subclassed. RNG domains,
capacity guard, and label cardinality are new TD600K semantics.
"""
from __future__ import annotations

from copy import copy
import hashlib
import json
import numpy as np
import torch
from torch.nn import functional as F

DOMAIN = "TD600K_CONTRASTIVE_SAMPLER/v1"


def keys_from_targets(targets):
    x = np.asarray(targets)
    if x.ndim != 2 or x.shape[1] != 128 or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected standardized FP32 OFFLINE targets")
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),np.float32(1e-12))


class Sampler:
    def __init__(self, keys, identities, labels, *, seed, role="train", event_groups=None,
                 alias_groups=None, device="cpu"):
        n = len(labels)
        if (role != "train" or type(seed) is not int or seed not in (10,11)
                or keys.shape != (n,128) or keys.dtype != np.float32
                or identities.shape != (n,32) or identities.dtype != np.uint8
                or labels.shape != (n,) or labels.dtype != np.int64
                or not np.array_equal(np.unique(labels),np.arange(6))
                or len(np.unique(identities,axis=0)) != n or not np.isfinite(keys).all()):
            raise ValueError("Expected authenticated unique six-class TRAIN keys")
        norms = np.linalg.norm(keys,axis=1)
        if not np.all((norms < 1e-8) | np.isclose(norms,1.,atol=2e-6,rtol=0)):
            raise ValueError("Contrastive keys are not normalized OFFLINE vectors")
        self.identities = identities.copy(); self.labels = labels.copy()
        self.keys = torch.tensor(keys,device=device)
        self.seed,self.stream = seed,"training"
        self.classes = [np.flatnonzero(labels == c) for c in range(6)]
        ids = [bytes(x) for x in identities]
        canonical = sorted(range(n),key=ids.__getitem__)
        self.tie_rank = np.empty(n,np.int64); self.tie_rank[canonical] = np.arange(n)
        self.tie_tensor = torch.tensor(self.tie_rank,device=self.keys.device)
        self.groups = []
        for grouping in (event_groups,alias_groups):
            if grouping is not None:
                grouping = np.asarray(grouping).copy()
                if grouping.shape != (n,) or grouping.dtype.kind not in "iuUS":
                    raise ValueError("Invalid authenticated exclusion groups")
                index = {}
                for row,value in enumerate(grouping.tolist()): index.setdefault(value,[]).append(row)
                self.groups.append((grouping,index))
        worst = np.ones(6,np.int64)
        if self.groups:
            for i in range(n):
                worst = np.maximum(worst,np.bincount(labels[list(self.excluded(i))],minlength=6))
        counts = np.bincount(labels,minlength=6)
        if np.any(counts-worst < 820):
            raise ValueError("Insufficient six-class capacity after exclusions: need 820 per class")
        self.capacity = dict(rows=n,class_counts=counts.tolist(),maximum_excluded_by_class=worst.tolist(),
            minimum_required_per_class=820,event_groups_available=event_groups is not None,
            alias_groups_available=alias_groups is not None,zero_keys=int(np.count_nonzero(norms < 1e-8)))

    def excluded(self, anchor):
        result = {int(anchor)}
        for grouping,index in self.groups:
            result.update(index[grouping[anchor].item()])
        return result

    def rng(self, epoch, anchor, component):
        if type(epoch) is not int or epoch < 1:
            raise ValueError("Epoch is one based")
        data = [DOMAIN,2026103102,self.seed,epoch,bytes(self.identities[anchor]).hex(),self.stream,component]
        digest = hashlib.sha256(json.dumps(data,separators=(",",":")).encode()).digest()
        return np.random.Generator(np.random.PCG64(int.from_bytes(digest,"little")))

    def diagnostic_sampler(self):
        result = copy(self); result.stream = "diagnostic"
        return result

    @staticmethod
    def draw(pool, size, blocked, rng, *, reference=False):
        # Preserve the donor's exact exclusion-dependent RNG calls. The slow
        # branch uses Python membership, independently of vectorized filtering.
        values = np.asarray(sorted(set(blocked).intersection(map(int,pool))),np.int64) if reference else np.asarray(sorted(blocked),np.int64)
        if not reference and len(values):
            ix = np.searchsorted(pool,values); good = ix < len(pool)
            values,ix = values[good],ix[good]
            values = values[pool[ix] == values]
        if len(pool)-len(values) < size:
            raise ValueError("Candidate quota unavailable")
        if not len(values): return pool[rng.choice(len(pool),size,replace=False)]
        if len(values) > len(pool)//4:
            blocked_values = set(values) if reference else None
            available = np.array([x for x in pool if x not in blocked_values],np.int64) if reference else pool[~np.isin(pool,values)]
            return available[rng.choice(len(available),size,replace=False)]
        proposal = pool[rng.choice(len(pool),min(len(pool),size+len(values)),replace=False)]
        if reference:
            blocked_values = set(values)
            result = np.array([x for x in proposal if x not in blocked_values],np.int64)[:size]
        else:
            ix = np.searchsorted(values,proposal); valid = ix < len(values)
            keep = np.ones(len(proposal),bool); keep[valid] = values[ix[valid]] != proposal[valid]
            result = proposal[keep][:size]
        if len(result) != size: raise ValueError("Exclusion capacity differs")
        return result

    def balanced(self, size, blocked, rng, classes=None, *, reference=False):
        classes = list(range(6)) if classes is None else list(classes)
        quotas = {c:size//len(classes) for c in classes}
        for cls in rng.permutation(classes)[:size%len(classes)]: quotas[int(cls)] += 1
        by_class = [set() for _ in range(6)]
        for row in blocked: by_class[self.labels[row]].add(row)
        return np.concatenate([self.draw(self.classes[c],quotas[c],by_class[c],rng,reference=reference) for c in classes])

    def sample(self, anchors, epoch, *, reference=False):
        anchors = np.asarray(anchors)
        if (anchors.ndim != 1 or anchors.dtype.kind not in "iu" or not len(anchors)
                or np.any(anchors < 0) or np.any(anchors >= len(self.labels))):
            raise ValueError("Invalid TRAIN contrastive anchors")
        if not reference:
            return self._accelerated(anchors,epoch)
        result = []
        for offset in range(0,len(anchors),8):
            rows = anchors[offset:offset+8]
            pools = np.stack([self.balanced(4096,self.excluded(i),self.rng(epoch,i,"H_pool"),
                [c for c in range(6) if c != self.labels[i]],reference=reference) for i in rows])
            ix = torch.tensor(pools,device=self.keys.device)
            with torch.no_grad(),torch.autocast(self.keys.device.type,enabled=False):
                similarity = (self.keys[ix]*self.keys[torch.tensor(rows,device=self.keys.device),None]).sum(-1)
            rankings = np.stack([np.lexsort((self.tie_rank[p],-v)) for p,v in zip(pools,similarity.cpu().numpy())])
            for i,pool,ranking in zip(rows,pools,rankings):
                positions = self.rng(epoch,i,"H_select").choice(np.arange(256,1024),256,replace=False)
                hard = pool[ranking[positions]]
                blocked = self.excluded(i); blocked.update(map(int,hard))
                same = self.draw(self.classes[self.labels[i]],256,blocked,self.rng(epoch,i,"S"),reference=reference)
                blocked.update(map(int,same))
                broad = self.balanced(512,blocked,self.rng(epoch,i,"G"),reference=reference)
                negative = np.concatenate((hard,same,broad))
                if len(np.unique(negative)) != 1024 or self.excluded(i).intersection(map(int,negative)):
                    raise ValueError("Negative uniqueness/exclusion invariant failed")
                result.append(np.concatenate(([i],negative)))
        return np.stack(result)

    def _accelerated(self, anchors, epoch):
        pools = np.stack([self.balanced(4096,self.excluded(i),self.rng(epoch,i,"H_pool"),
            [c for c in range(6) if c != self.labels[i]]) for i in anchors])
        positions = np.stack([self.rng(epoch,i,"H_select").choice(np.arange(256,1024),256,replace=False) for i in anchors])
        all_pools = torch.tensor(pools,device=self.keys.device)
        all_anchors = torch.tensor(anchors,device=self.keys.device)
        with torch.no_grad(),torch.autocast(self.keys.device.type,enabled=False):
            # Freeze the reference reduction at <=8 queries; upload indices
            # once, queue all kernels, then read only selected hard indices once.
            scores = torch.cat([(self.keys[all_pools[start:start+8]]*
                self.keys[all_anchors[start:start+8],None]).sum(-1) for start in range(0,len(anchors),8)])
            tie = self.tie_tensor[all_pools]
            canonical = torch.argsort(tie,dim=1,stable=True)
            ranked = torch.argsort(scores.gather(1,canonical),dim=1,descending=True,stable=True)
            chosen = canonical.gather(1,ranked.gather(1,torch.tensor(positions,device=self.keys.device)))
            hard = all_pools.gather(1,chosen).cpu().numpy()
        result = []
        for i,h in zip(anchors,hard):
            blocked = self.excluded(i); blocked.update(map(int,h))
            same = self.draw(self.classes[self.labels[i]],256,blocked,self.rng(epoch,i,"S"))
            blocked.update(map(int,same))
            broad = self.balanced(512,blocked,self.rng(epoch,i,"G"))
            negative = np.concatenate((h,same,broad))
            if len(np.unique(negative)) != 1024 or self.excluded(i).intersection(map(int,negative)):
                raise ValueError("Accelerated candidate identity/exclusion invariant failed")
            result.append(np.concatenate(([i],negative)))
        return np.stack(result)

    def candidate_keys(self, candidates):
        x = np.asarray(candidates)
        if x.ndim != 2 or x.shape[1] != 1025 or x.dtype.kind not in "iu" or np.any(x < 0) or np.any(x >= len(self.labels)):
            raise ValueError("Malformed contrastive candidates")
        return self.keys[torch.tensor(x,device=self.keys.device)]


def loss(query, keys):
    if (query.ndim != 2 or query.shape[1] != 128 or keys.shape != (len(query),1025,128)
            or not torch.isfinite(query).all() or not torch.isfinite(keys).all()):
        raise ValueError("Invalid full contrastive objective tensors")
    q = F.normalize(query.float(),dim=-1,eps=1e-12)
    logits = torch.bmm(keys.detach().float(),q.unsqueeze(-1)).squeeze(-1)/.1
    return F.cross_entropy(logits,torch.zeros(len(query),device=query.device,dtype=torch.long))
