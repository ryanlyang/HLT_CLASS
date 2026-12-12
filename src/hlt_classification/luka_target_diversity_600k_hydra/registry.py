"""Pure, defensive registry expansion with rational coefficients and true DAG."""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
from importlib.resources import files
import json

from . import contracts as c


def design():
    return deepcopy(_design())


@lru_cache(maxsize=1)
def _design():
    return json.loads(files(__package__).joinpath("registry.json").read_text(encoding="utf-8"))


def registry():
    value = design()
    validate_design(value)
    return c.artifact("SCIENCE_REGISTRY", design=value)


def validate_design(value):
    if value["format"] != "TD600K_DESIGN_REGISTRY/v1" or value["design_only"] is not True:
        raise ValueError("Not the frozen design registry")
    teachers, students = value["teachers"], value["student_templates"]
    if (len(teachers) != 24 or len(students) != 49 or value["student_seeds"] != [10, 11]
            or len({x["id"] for x in teachers}) != 24 or len({x["id"] for x in students}) != 49):
        raise ValueError("Scientific registry cardinality differs")
    banks = value["bank_coordinates"]
    if sum(banks.values()) != 8064:
        raise ValueError("Bank inventory differs")
    for alias, target in value["bank_aliases"].items():
        if alias in banks or target not in banks:
            raise ValueError("Invalid bank alias")
    mixes = 0
    lower = set()
    for row in students:
        if row["id"].startswith(("T", "Q", "F1-", "X-")):
            weights = [Fraction(*g["weight"]) for g in row["groups"]]
            if any(w <= 0 for w in weights) or sum(weights) != (5 if "_W05" in row["id"] else 10):
                raise ValueError("Additional weight budget differs")
            if "_W05" in row["id"]:
                lower.add(row["id"])
        mixes += row["id"].startswith(("F1-", "X-"))
    if mixes != 11 or lower != {f"{x}_W05" for x in ("T02", "T04", "T06", "T09", "Q01", "Q03", "Q05", "Q07")}:
        raise ValueError("Mixtures/lower-budget registrations differ")
    return value


def resolve_bank(name):
    d = design()
    target = d["bank_aliases"].get(name, name)
    if target not in d["bank_coordinates"]:
        raise ValueError("Unregistered bank")
    return target


def template(name):
    for row in design()["student_templates"]:
        if row["id"] == name:
            return deepcopy(row)
    raise ValueError("Unregistered student configuration")


@lru_cache(maxsize=1)
def fits():
    d = _design()
    return tuple([x["id"] for x in d["teachers"]] +
                 [f'{x["id"]}_s{s}' for x in d["student_templates"] for s in c.SEEDS])


def cell(task):
    return deepcopy(_cell(task))


@lru_cache(maxsize=122)
def _cell(task):
    if task not in fits():
        raise ValueError("Unregistered scientific fit")
    for row in design()["teachers"]:
        if row["id"] == task:
            return dict(deepcopy(row), role="teacher")
    name, seed = task.rsplit("_s", 1)
    return dict(template(name), id=task, configuration=name, seed=int(seed), role="student", view="D000")


@lru_cache(maxsize=122)
def required_banks(task):
    row = cell(task)
    if row["role"] == "teacher":
        return ("O",) if row.get("bank") == "U" else ()
    base = row["base"]
    names = set() if base == "CE" else {"U"} if base == "W5" else {"U", "C", "F"}
    if base == "MULTI3_C":
        names.add("O")
    names.update(resolve_bank(g["target"]) for g in row["groups"])
    return tuple(sorted(names))


def dependencies():
    producers = {x["bank"]: x["id"] for x in design()["teachers"] if x.get("bank") is not None}
    result = {task: tuple(producers[b] for b in required_banks(task)) for task in fits()}
    visited, active = set(), set()
    def visit(task):
        if task in active:
            raise ValueError("Cyclic fit dependencies")
        if task in visited:
            return
        active.add(task)
        for parent in result[task]:
            if parent not in result:
                raise ValueError("Missing producer")
            visit(parent)
        active.remove(task)
        visited.add(task)
    for task in result:
        visit(task)
    return result


def slots(name):
    """Ordered semantic slots; width and loss reduction are independently explicit."""
    if name in ("O_REPEAT_POOL", "O_REPEAT_QUERY"):
        return [(f"class{c}_slot0", 128) for c in range(6)]
    name = resolve_bank(name)
    if name == "Q05":
        return [("global", 128)] + [(f"class{c}_slot0", 128) for c in range(6)]
    if name.startswith("Q"):
        count, width = {"Q02": (1, 64), "Q03": (2, 64), "Q04": (4, 32)}.get(name, (1, 128))
        return [(f"class{c}_slot{m}", width) for c in range(6) for m in range(count)]
    if name == "T05":
        return [("global", 128), ("primary", 128)]
    if name == "T08":
        return [("small_scale", 128), ("large_scale", 128)]
    return [("global", 128)]
