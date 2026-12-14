"""Independent collection embeddings, one Weaver ParT and removable supervision."""
from __future__ import annotations

import torch
from torch import nn

from ..models.scouting_particle_transformer import scouting_particle_transformer_config
from .contracts import TEACHERS


CONTRACT = "SCOUTING_RUN3_PILOT_MODEL/v1"


class NativeTagger(nn.Module):
    """Only the native tagger is needed for prediction or teacher target export."""

    def __init__(self, *, full_offline=False):
        super().__init__()
        from weaver.nn.model.ParticleTransformer import Embed, ParticleTransformer, SequenceTrimmer

        config = scouting_particle_transformer_config()
        dims = config["embed_dims"]
        self.widths = (30, 7, 11) if full_offline else (19, 7)
        self.embeds = nn.ModuleList(Embed(n, dims) for n in self.widths)
        self.trim = nn.ModuleList(SequenceTrimmer(enabled=True) for _ in self.widths)
        config.update(input_dim=dims[-1], embed_dims=[], trim=False, fc_params=None, num_classes=6)
        self.part = ParticleTransformer(**config)
        self.classifier = nn.Linear(dims[-1], 6)

    def encode(self, *groups):
        if len(groups) != len(self.widths):
            raise ValueError("Incorrect collection count")
        tokens, vectors, masks = [], [], []
        for (x, v, mask), width, embed, trim in zip(groups, self.widths, self.embeds, self.trim):
            if (x.ndim != 3 or x.size(1) != width or v.shape != (len(x), 4, x.size(2))
                    or mask.shape != (len(x), 1, x.size(2)) or mask.dtype != torch.bool):
                raise ValueError("Unexpected particle input shape or mask")
            x, v, mask, _ = trim(x, v, mask)
            tokens.append(embed(x))
            vectors.append(v)
            masks.append(mask)
        return self.part(torch.cat(tokens, 1), torch.cat(vectors, 2), torch.cat(masks, 2))

    def forward(self, *groups):
        return self.classifier(self.encode(*groups))


def predictor():
    return nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))


class PilotFit(nn.Module):
    def __init__(self, name):
        super().__init__()
        teachers = TEACHERS[name]
        self.native = NativeTagger(full_offline=name == "OFFLINE")
        self.embedding_heads = nn.ModuleDict({k: predictor() for k in teachers})
        self.logit_heads = nn.ModuleDict({k: nn.Linear(128, 6) for k in teachers})
        self.offline_query = predictor() if name == "DE000" else None

    def forward(self, *groups):
        jet = self.native.encode(*groups)
        scores = self.native.classifier(jet)
        with torch.autocast(device_type=jet.device.type, enabled=False):
            jet = jet.float()
            predicted = {k: head(jet) for k, head in self.embedding_heads.items()}
            logits = {k: head(jet) for k, head in self.logit_heads.items()}
            query = None if self.offline_query is None else self.offline_query(jet)
        return scores, jet, predicted, logits, query
