"""Auxiliary regression, logit distillation and six-class train-only retrieval."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from . import contracts as c


def standardize(embeddings):
    if (embeddings.ndim != 2 or embeddings.shape[1] != 128 or not len(embeddings)
            or embeddings.dtype != np.float32 or not np.isfinite(embeddings).all()):
        raise ValueError("Invalid TRAIN embeddings")
    mean = embeddings.mean(axis=0, dtype=np.float64)
    scale = np.maximum(embeddings.std(axis=0, dtype=np.float64), .001)
    return ((embeddings - mean) / scale).astype(np.float32), mean, scale


def teacher_bank(train, arrays, device):
    if train.role != "train":
        raise PermissionError("Teacher banks are TRAIN only")
    if (not np.array_equal(arrays["identities"], train.ids)
            or not np.array_equal(arrays["labels"], train.labels)):
        raise ValueError("Teacher identity or label mismatch")
    n = len(train.ids)
    targets, logits = arrays["targets"], arrays["logits"]
    if (targets.shape != (n, 128) or logits.shape != (n, 6)
            or targets.dtype != np.float32 or logits.dtype != np.float32
            or not np.isfinite(targets).all() or not np.isfinite(logits).all()
            or np.max(np.abs(targets.mean(0, dtype=np.float64))) > 1e-5
            or np.max(targets.std(0, dtype=np.float64)) > 1.00001):
        raise ValueError("Teacher bank dimensions, scale or values differ")
    return (torch.from_numpy(targets).to(device), torch.from_numpy(logits).to(device))


class OfflineMatching:
    """One positive, broad and same-class draws, and semi-hard other-class negatives."""

    def __init__(self, train, offline, config):
        if train.role != "train" or len(offline) != len(train.labels):
            raise ValueError("Contrastive keys require aligned TRAIN rows")
        self.labels = train.labels
        self.groups = [np.flatnonzero(train.labels == k) for k in range(6)]
        self.keys = F.normalize(offline.detach().float(), dim=1)
        self.cfg = config
        required = (config["broad"] + 5)//6 + max(config["same"]+1, (config["pool"]+4)//5)
        if min(map(len, self.groups)) < required:
            raise ValueError("Insufficient distinct TRAIN negatives")

    @staticmethod
    def _quota(count, classes, rng):
        q = np.zeros(6, np.int64)
        q[classes] = count // len(classes)
        q[rng.permutation(classes)[:count % len(classes)]] += 1
        return q

    @torch.no_grad()
    def candidates(self, ix, rng):
        cfg = self.cfg
        # A single draw without replacement per class guarantees disjoint components.
        broad, same, pools, ranks = [], [], [], []
        for i in ix:
            k = self.labels[i]
            others = np.delete(np.arange(6), k)
            b = self._quota(cfg["broad"], np.arange(6), rng)
            pool = self._quota(cfg["pool"], others, rng)
            g, h = [], []
            for j, group in enumerate(self.groups):
                n = b[j] + (cfg["same"] if j == k else pool[j])
                pos = rng.choice(len(group)-int(j == k), size=n, replace=False)
                if j == k:
                    pos += pos >= np.searchsorted(group, i)
                    same.append(group[pos[b[j]:]])
                else:
                    h.append(group[pos[b[j]:]])
                g.append(group[pos[:b[j]]])
            broad.append(np.concatenate(g))
            pools.append(np.concatenate(h))
            lo, hi = cfg["ranks"]
            ranks.append(rng.choice(hi-lo+1, cfg["hard"], replace=False) + lo-1)
        device = self.keys.device
        anchor = torch.as_tensor(ix, device=device)
        proposal = torch.as_tensor(np.stack(pools), device=device)
        positions = torch.as_tensor(np.stack(ranks), device=device)
        fixed = torch.as_tensor(np.column_stack((ix, np.stack(same), np.stack(broad))), device=device)
        # Bound temporary storage even for B128 and 4096 proposals per jet.
        scores = torch.cat([torch.bmm(self.keys[p], self.keys[a, :, None]).squeeze(2)
                            for p, a in zip(proposal.split(16), anchor.split(16))])
        rank = torch.argsort(scores, dim=1, descending=True, stable=True)
        hard = proposal.gather(1, rank.gather(1, positions))
        return torch.cat((fixed, hard), 1)

    def loss(self, query, ix, rng):
        candidates = self.candidates(ix, rng)
        q = F.normalize(query.float(), dim=1)
        logits = torch.bmm(self.keys[candidates], q.unsqueeze(-1)).squeeze(-1)
        return F.cross_entropy(logits / self.cfg["temperature"],
                               torch.zeros(len(ix), device=q.device, dtype=torch.long))


def objective(stage, outputs, labels, banks, ix, recipe, progress, *, matching=None, rng=None):
    scores, _, predictions, logits, query = outputs
    teachers = c.TEACHERS[stage]
    if (tuple(banks) != teachers or tuple(predictions) != teachers or tuple(logits) != teachers
            or (matching is not None) != (stage == "DE000") or (query is not None) != (stage == "DE000")):
        raise ValueError("Unexpected pilot supervision")
    terms = {"ce": F.cross_entropy(scores.float(), labels)}
    t = recipe["kd_temperature"]
    if teachers:
        index = torch.as_tensor(ix, device=scores.device)
        for name in teachers:
            target, teacher_logits = banks[name]
            embedding = F.smooth_l1_loss(predictions[name], target[index])
            kd = F.kl_div(F.log_softmax(logits[name]/t, dim=1),
                          F.softmax(teacher_logits[index]/t, dim=1), reduction="batchmean") * t**2
            terms["embedding_"+name] = recipe["embedding_weight"] * embedding / len(teachers)
            terms["kd_"+name] = recipe["logit_weight"] * kd / len(teachers)
    if matching is not None:
        cfg = recipe["contrastive"]
        weight = cfg["weight"] * min(1., progress/cfg["ramp_epochs"])
        terms["contrastive"] = weight * matching.loss(query, ix, rng)
    total = sum(terms.values())
    if not torch.isfinite(total):
        raise ValueError("Nonfinite pilot loss")
    return total, terms
