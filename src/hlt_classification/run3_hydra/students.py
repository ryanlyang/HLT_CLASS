"""Fit construction and the precise boundary between training and deployment."""
import torch
from torch import nn
from torch.nn import functional as fn

from ..run3_pilot.model import PilotFit, NativeTagger
from . import graphs, native, sets, targets, teachers
from .registry import FITS, LADDER, LOCAL, SUMMARY, WIDTH
from .contracts import require


def projection(dim,output):
    return nn.Sequential(nn.Linear(dim,128),nn.GELU(),nn.Linear(128,output))


def component(k):
    return k.replace('CONTEXT.','FROZEN.').replace('S.full_detached','S.full')


class Fit(nn.Module):
    def __init__(self,spec,common_state=None):
        super().__init__()
        self.spec = spec
        self.seeds = {'base':12345}
        name = spec.name
        if spec.student or name in LADDER or name=='COMMON':
            self.net = PilotFit('DE000' if spec.student else 'M0HLT' if name=='COMMON' else name)
        elif name in ('T02','T06'):
            with native.initialization(self.seeds,'graph',name,128):
                self.net = graphs.GraphTeacher(name=='T02')
        elif name=='Q07':
            self.net = teachers.QueryTeacher(self.seeds)
        elif name.startswith('SCOUT_SV'):
            self.net = teachers.ScoutingWithSV(name.endswith('MATCH'),self.seeds)
        else:
            self.net = teachers.Correction(name,common_state,self.seeds)
        # Replicas flatten parameters in registration order. Keep the native
        # tagger at offset zero, exactly as in Deployment. A variable-width
        # head before it can change CUDA alignment and the last bits of logits.
        self.heads = nn.ModuleDict()
        for k,_ in spec.terms:
            if k=='existing_embedding_increment':
                continue
            size = WIDTH.get(k)
            if k in LOCAL+SUMMARY:
                size = targets.width(k)
            with native.initialization(self.seeds,'student',component(k),size):
                self.heads[k.replace('.','_')] = (sets.Decoder(k) if k in sets.SETS else
                                                  projection(256 if k in LOCAL else 128,size))

    @property
    def selected(self):
        return self.net.native if isinstance(self.net,PilotFit) else self.net

    def forward(self,groups,side,target):
        if not isinstance(self.net,PilotFit):
            return self.net(groups,side)
        if not self.training:
            jet = self.selected.encode(*(g[:3] for g in groups))
            out = {'logits':self.selected.classifier(jet)}
            if self.spec.name in LADDER:
                out['E'] = jet
            return out
        z,h,t,padding,pos = native.forward_native(self.selected,groups)
        result = {'logits':z,'E':h,'base':{k:m(h) for k,m in self.net.embedding_heads.items()},
                  'kd':{k:m(h) for k,m in self.net.logit_heads.items()},
                  'trim':torch.tensor([v.shape[1] for v in pos],device=h.device).expand(len(h),-1)}
        if self.net.offline_query is not None:
            result['query'] = self.net.offline_query(h)
        losses, diag = {}, {}
        for k,_ in self.spec.terms:
            if k=='existing_embedding_increment':
                continue
            head = self.heads[k.replace('.','_')]
            if k in sets.SETS:
                pred = head(h,t,padding,pos[0].size(1))
                rows = []
                for kind,y in pred.items():
                    loss,diag[kind] = sets.set_rows(kind,y,target[kind],target[kind+'_mask'])
                    rows.append(loss)
                losses[k] = torch.stack(rows).mean(0)
            elif k in LOCAL:
                width = pos[0].size(1)
                pred = head(torch.cat((t[:,:width],h[:,None].expand(-1,width,-1)),2))
                losses[k] = targets.local_rows(pred,target,pos[0])
                diag['charged_count'] = (pos[0]>=0).sum(1).float()
            elif k in SUMMARY:
                losses[k] = targets.summary_rows(k,head(h),target)
                diag['field_count'] = target['valid'].sum(1).float()
            else:
                y = target[k]
                pred = head(h)
                require(pred.shape==y.shape,'Regression dimensions differ')
                if k.endswith('.Z'):
                    pred = pred-pred.mean(1,keepdim=True)
                losses[k] = fn.smooth_l1_loss(pred,y,reduction='none').mean(1)
                diag[k] = torch.stack((fn.cosine_similarity(pred.detach(),y,dim=1),
                                       (y.norm(dim=1)>0).float()),1)
        result.update(extras=losses,diagnostics=diag)
        return result


def build_fit(spec, common_state=None):
    require(FITS.get(spec.name)==spec,'Unregistered fit')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12345)
        return Fit(spec,common_state)


class Deployment(nn.Module):
    """Strict Scouting-only reader. No training graph or teacher state."""
    def __init__(self,state):
        super().__init__()
        self.native = native.restore(NativeTagger(),state)
        self.eval()

    def forward(self,groups,side,target):
        require(not side and not target and not self.training,'Invalid deployment input')
        return {'logits':self.native(*(g[:3] for g in groups))}
