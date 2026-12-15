"""Privileged producers. Every exported representation lies on the classification path."""
import torch
from torch import nn

from ..run3_pilot.model import NativeTagger
from . import native, graphs, views
from .registry import FROZEN, MULTI
from .contracts import require


class Evidence(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(165,128),nn.GELU(),nn.Linear(128,128),nn.LayerNorm(128))
        self.cls = nn.Parameter(torch.empty(1,1,128))
        nn.init.trunc_normal_(self.cls,std=.02)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(128,4,256,0.,'gelu',
                                        batch_first=True,norm_first=True) for _ in range(2))
        self.head = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,width),nn.LayerNorm(width))

    def forward(self,x,valid):
        z = torch.cat((self.cls.expand(len(x),1,128),self.stem(x)),1)
        for layer in self.blocks:
            z = layer(z,src_key_padding_mask=nn.functional.pad(~valid,(1,0),value=False))
        return self.head(z[:,0]).masked_fill(~valid.any(1,keepdim=True),0.)


def objects(mode,groups,side,t=None,pos=None):
    """Gather the exact ordinary context. No approximate cross-view join here."""
    if mode=='context':
        p4 = groups[0][1].transpose(1,2)
        mask = groups[0][2][:,0]
        ordinary = mask
        measurements = p4.new_zeros((*mask.shape,30))
        # The common encoder has already dropped trailing padding. A padded
        # position must never index that shorter memory or a neutral token.
        join = torch.arange(mask.size(1),device=mask.device).expand_as(mask).masked_fill(~ordinary,-1)
    else:
        f,v = side['F'],side['V']
        ordinary = side['ordinary']
        mask = side['F_valid']
        measurements = torch.where(ordinary[:,:,None],
            nn.functional.pad(f[:,:,views.EXTRA_IX],(0,19)),f[:,:,:30])
        p4 = f[:,:,-4:]
        join = side.get('join')
    if t is None:
        context = p4.new_zeros((*mask.shape,128))
    else:
        # Frozen and JOINT common trimmers are lossless and only remove trailing padding.
        rank = torch.arange(pos.size(1),device=mask.device)
        require(torch.equal(pos,pos.where(pos<0,rank)),'Unstable common order')
        require(not ((join[ordinary]<0)|(join[ordinary]>=pos.size(1))).any(),'Missing common token')
        context = native.gather(t,join).masked_fill(~ordinary[:,:,None],0.)
    appended = mask & ~ordinary
    vertex = torch.zeros_like(mask)
    if mode!='context':
        mask = torch.cat((mask,side['V_valid']),1)
        vertex = torch.cat((vertex,side['V_valid']),1)
        ordinary,appended = [nn.functional.pad(x,(0,10)) for x in (ordinary,appended)]
        p4 = torch.cat((p4,v[:,:,-4:]),1)
        context = nn.functional.pad(context,(0,0,0,10))
        measurements = torch.cat((measurements,nn.functional.pad(v[:,:,:11],(0,19))),1)
    coord,_ = graphs.coordinates(p4)
    kind = torch.stack((ordinary,appended,vertex),-1).float()
    raw = torch.cat((context,measurements,coord[:,:,:4],kind),-1).masked_fill(~mask[:,:,None],0.)
    if mode != 'multi':
        return [(raw,mask)]
    one,two = raw.clone(),raw.clone()
    one[:,:,133:158] = 0.
    two[:,:,128:133] = 0.
    return [(one,ordinary),(two,ordinary),(raw,appended),(raw,vertex)]


class Correction(nn.Module):
    def __init__(self,name,common_state,table):
        super().__init__()
        self.mode = name.lower()
        self.frozen = name in FROZEN
        if name!='EXTRA':
            self.common = NativeTagger()
            if self.frozen:
                require(common_state is not None,'Missing selected COMMON')
                native.restore(self.common,common_state).requires_grad_(False).eval()
        width = {'MULTI':32,'EXTRA':128}.get(name,64)
        with native.initialization(table,'correction','evidence',width):
            self.branches = nn.ModuleList(Evidence(width) for _ in range(4 if name=='MULTI' else 1))
            if name=='EXTRA':
                self.classifier = nn.Linear(width,6)
            else:
                self.gate = nn.Linear(128+width*len(self.branches),128)
                nn.init.zeros_(self.gate.weight)
                nn.init.constant_(self.gate.bias,-2.)
                self.w = nn.Linear(width*len(self.branches),128,bias=False)
                nn.init.xavier_uniform_(self.w.weight)
        self.train()

    def train(self,mode=True):
        super().train(mode)
        if self.frozen:
            self.common.eval()
        elif self.mode=='joint':
            self.common.trim.eval()
        return self

    def correct(self,h,e):
        g = self.gate(torch.cat((h,e),1)).sigmoid()
        d = g*self.w(e)
        return self.common.classifier(h+d),d,g

    def forward(self,groups,side):
        if self.mode=='extra':
            e = self.branches[0](*objects(self.mode,groups,side)[0])
            return {'logits':self.classifier(e),'E':e}
        # SequenceTrimmer advances even in eval for the first five calls. A frozen
        # checkpoint (including short fixtures) must preserve those counters.
        counters = [(m._counter,m._counter.clone()) for m in self.common.trim] if self.frozen else []
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            z0,h,t,_,pos = native.forward_native(self.common,groups)
        for buffer,original in counters:
            buffer.copy_(original)
        args = objects(self.mode,groups,side,t,pos[0])
        blocks = [m(x,mask) for m,(x,mask) in zip(self.branches,args,strict=True)]
        e = torch.cat(blocks,1)
        z,d,g = self.correct(h,e)
        out = dict(logits=z)
        if self.mode=='multi':
            out.update({k.split('.')[1]:block for k,block in zip(MULTI,blocks)})
        else:
            out['E'] = e
        if self.mode!='joint':
            out['D'] = d
        if self.mode=='frozen':
            out['z0'] = z0
        if not self.training:
            zero = torch.zeros_like(e)
            require(torch.equal(self.correct(h,zero)[0],z0),'Nonzero correction on empty input')
            out['audit_z0'] = z0
            out['audit_gate'] = ((g<.01)|(g>.99)).float().mean(1)
            out['audit_e_norm'] = e.norm(dim=1)
            out['audit_d_norm'] = d.norm(dim=1)
            out['audit_delta'] = (z-z0).norm(dim=1)
            if self.mode=='multi':
                for i,k in enumerate(MULTI):
                    ablated = e.clone()
                    ablated[:,32*i:32*i+32] = 0.
                    out['audit_without_'+k] = self.correct(h,ablated)[0]
                    out['audit_active_'+k] = args[i][1].any(1).float()
        return out


class ScoutingWithSV(nn.Module):
    def __init__(self,matched,table):
        super().__init__()
        from weaver.nn.model.ParticleTransformer import Embed,SequenceTrimmer
        self.net = NativeTagger()
        with native.initialization(table,'sv','vertex',11):
            self.net.embeds.append(Embed(11,[128,512,128]))
            self.net.trim.append(SequenceTrimmer(enabled=True))
            self.net.widths += (11,)
        self.extra = None
        if matched:
            with native.initialization(table,'sv','projection',12):
                self.extra = nn.Sequential(nn.Linear(12,64),nn.GELU(),nn.Linear(64,128))
                nn.init.zeros_(self.extra[-1].weight)
                nn.init.zeros_(self.extra[-1].bias)

    def forward(self,groups,side):
        addition = (self.extra,side['matched']) if self.extra is not None else None
        z,h,*_ = native.forward_native(self.net,groups,addition)
        return {'logits':z,'E':h}


class QueryTeacher(nn.Module):
    def __init__(self,table):
        super().__init__()
        self.net = NativeTagger(full_offline=True)
        del self.net.classifier,self.net.part.cls_token
        with native.initialization(table,'query','six',128):
            self.queries = nn.Parameter(torch.empty(6,1,128))
            nn.init.trunc_normal_(self.queries,std=.02)
            self.output = nn.ModuleList(nn.Linear(128,1) for _ in range(6))

    def forward(self,groups,side):
        x,mask,_ = native.encode_groups(self.net,groups)
        part = self.net.part
        result = {}
        logits = []
        for i,linear in enumerate(self.output):
            q = self.queries[i].expand(len(x),1,128)
            for block in part.cls_blocks:
                q = block(x,x_cls=q,padding_mask=mask)
            result[f'q{i}'] = part.norm(q[:,0])
            logits.append(linear(result[f'q{i}']))
        result['logits'] = torch.cat(logits,1)
        return result
