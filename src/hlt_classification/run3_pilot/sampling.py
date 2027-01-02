"""Equal-class TRAIN draws with a fixed exposure budget and independent epoch RNG."""
from __future__ import annotations

import hashlib

import numpy as np

from . import contracts as c

CONTRACT = "SCOUTING_RUN3_EQUAL_CLASS_SAMPLING/v1"
SAMPLER = "PCG64_equal_class_replacement_global_shuffle_per_epoch"
PROFILE = "equal_class"


def recipe(mode):
    result = c.recipe(mode)
    result.update(sampler=SAMPLER, sampling_contract=CONTRACT, sampling_replacement=True,
                  draws_per_epoch=12_288 if mode == "mini" else 600_000,
                  loss_class_weights=None, pt_sampling=None)
    return result


def draws(recipe):
    if recipe["sampler"] == SAMPLER:
        n = recipe.get("draws_per_epoch")
        if (recipe.get("sampling_contract") != CONTRACT
                or recipe.get("sampling_replacement") is not True
                or type(n) is not int or n <= 0 or n % 6):
            raise ValueError("Invalid equal-class sampling recipe")
        return n
    if recipe["sampler"] != c.recipe("pilot")["sampler"]:
        raise ValueError("Unknown TRAIN sampler")
    return sum(recipe["quotas"]["train"])


def order(train, recipe, epoch):
    if train.role != "train":
        raise PermissionError("Sampling is TRAIN only")
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Epoch must be a positive integer")
    y = train.labels
    if (y.ndim != 1 or y.dtype != np.int64 or len(y) != len(train.ids)
            or not np.array_equal(np.unique(y), np.arange(6))
            or np.bincount(y, minlength=6).tolist() != list(recipe["quotas"]["train"])):
        raise ValueError("TRAIN class inventory differs from the registered sampler")
    n = draws(recipe)
    if recipe["sampler"] != SAMPLER:
        # Preserve the v1 natural permutation and RNG exactly.
        return np.random.default_rng([recipe["seed"], epoch]).permutation(len(y))
    # All fits use the same ordered TRAIN identities, class pools and RNG seeds.
    rng = np.random.Generator(np.random.PCG64([recipe["seed"], epoch, 2]))
    holes = recipe.get("jc2_excluded_qcd_ranks_v2", [])
    if holes:
        # Reproduce every unaffected draw, including the global shuffle. Redraw
        # only missing QCD draws from retained QCD using an independent stream.
        pool = np.flatnonzero(y == 0)
        if (holes != sorted(set(holes)) or any(type(i) is not int or
                not 0 <= i < len(pool)+len(holes) for i in holes)):
            raise ValueError("Invalid original QCD ranks")
        original = np.full(len(pool)+len(holes), -1, np.int64)
        good = np.ones(len(original), bool)
        good[holes] = False
        original[good] = pool
        qcd = rng.choice(original, n//6, replace=True)
        refill = np.random.default_rng([recipe["seed"], epoch, 2, 85])
        qcd[qcd < 0] = refill.choice(pool, int((qcd < 0).sum()), replace=True)
        chosen = np.concatenate([qcd]+[rng.choice(np.flatnonzero(y == k), n//6, replace=True)
                                       for k in range(1,6)])
    else:
        chosen = np.concatenate([rng.choice(np.flatnonzero(y == k), n//6, replace=True)
                                 for k in range(6)])
    rng.shuffle(chosen)
    return chosen


def evidence(train, recipe, epoch):
    """Publish the reproducible exposure counts and identity order for a balanced epoch."""
    ix = order(train, recipe, epoch)
    unique, counts = np.unique(ix, return_counts=True)
    return c.record("SAMPLING", {}, sampler_contract=CONTRACT, epoch=epoch,
                    draws=len(ix), unique_jets=len(unique), maximum_jet_exposures=int(counts.max()),
                    class_exposures=np.bincount(train.labels[ix], minlength=6).tolist(),
                    class_unique=np.bincount(train.labels[unique], minlength=6).tolist(),
                    identity_order_sha256=hashlib.sha256(train.ids[ix].tobytes()).hexdigest())


def validate_evidence(obj, recipe, epoch):
    c.validate_content_hash(obj, expected_contract=c.PREFIX + "SAMPLING/v1")
    n = draws(recipe)
    unique = obj["class_unique"]
    if (obj["sampler_contract"] != CONTRACT or obj["epoch"] != epoch or obj["parents"] != {}
            or obj["draws"] != n or obj["class_exposures"] != [n//6]*6
            or len(unique) != 6 or any(type(k) is not int or k < 1 for k in unique)
            or any(k > min(n//6, q) for k,q in zip(unique, recipe["quotas"]["train"], strict=True))
            or sum(unique) != obj["unique_jets"] or obj["maximum_jet_exposures"] < 1
            or len(obj["identity_order_sha256"]) != 64):
        raise ValueError("Balanced epoch exposure evidence differs")
