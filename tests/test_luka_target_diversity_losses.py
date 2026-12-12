from fractions import Fraction
from types import SimpleNamespace
import math
import pytest
import torch

from hlt_classification.luka_target_diversity_600k_hydra import registry as r,losses


@pytest.mark.parametrize("row",r.design()["student_templates"],ids=lambda x:x["id"])
def test_every_student_objective_against_scalar_budget(row):
    names=[] if row["base"]=="CE" else ["U"] if row["base"]=="W5" else ["U","C","F"]
    names += [g["target"] for g in row["groups"]]
    predictions={name:{slot:torch.ones(2,d,requires_grad=True) for slot,d in r.slots(name)} for name in names}
    targets={name:{slot:torch.zeros(2,d) for slot,d in r.slots(name)} for name in names}
    net=SimpleNamespace(definition=row,predictors=predictions,predictions=predictions,query=torch.ones(2,128,requires_grad=True))
    logits=torch.zeros(2,6,requires_grad=True)
    keys=torch.zeros(2,1025,128) if row["base"]=="MULTI3_C" else None
    value,parts=losses.student(net,logits,torch.tensor([0,2]),targets,position=3,keys=keys)
    base=0 if row["base"]=="CE" else 5 if row["base"]=="W5" else 10
    extra=float(Fraction(*row.get("existing_increment",[0,1])))+sum(float(Fraction(*g["weight"])) for g in row["groups"])
    expected=math.log(6)+.5*(base+extra)+(.3*math.log(1025) if keys is not None else 0)
    assert value.item()==pytest.approx(expected,rel=1e-6)
    value.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for group in predictions.values() for p in group.values())
    # Auxiliary objectives never feed the native classifier.
    torch.testing.assert_close(logits.grad,torch.softmax(logits,dim=-1)/2-torch.nn.functional.one_hot(torch.tensor([0,2]),6)/2)


def test_q09_label_is_loss_only_and_inactive_heads_have_zero_gradients():
    pred={s:torch.ones(2,d,requires_grad=True) for s,d in r.slots("Q09")}
    target={s:torch.zeros_like(v) for s,v in pred.items()}
    value=losses.family("Q09",pred,target,torch.tensor([0,2])); value.backward()
    assert pred["class0_slot0"].grad[0].sum()==pytest.approx(.5)
    assert pred["class0_slot0"].grad[1].sum()==pytest.approx(.25)
    assert pred["class2_slot0"].grad[1].sum()==pytest.approx(.25)
    assert pred["class1_slot0"].grad is not None and pred["class1_slot0"].grad.abs().sum()==0


def test_q05_half_global_half_classes_and_q07_missing_pairs():
    pred={s:torch.full((2,d),2. if s=="global" else 0.,requires_grad=True) for s,d in r.slots("Q05")}
    target={s:torch.zeros_like(v) for s,v in pred.items()}
    assert losses.family("Q05",pred,target,torch.tensor([1,2])).item()==pytest.approx(.75)
    logits=torch.zeros(2,6,requires_grad=True)
    labels=torch.ones(2,dtype=torch.long)
    assert losses.teacher("Q07",logits,labels).item()==pytest.approx(math.log(6)+math.log(2)/5)
    q06=losses.teacher("Q06",logits,labels)
    assert q06.item()==pytest.approx(math.log(2))
    q06.backward()
    assert torch.isfinite(logits.grad).all()
