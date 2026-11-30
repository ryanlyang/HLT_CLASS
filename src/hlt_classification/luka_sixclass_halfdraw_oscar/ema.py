"""A training-only shadow of the native HLT graph, with no optimizer or RNG use."""
import torch
from . import contracts as c


class Average:
    def __init__(self, student):
        self.model = student.deployed().to(next(student.parameters()).device).eval()
        self.model.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, student):
        source = student.state_dict()
        for key, value in self.model.state_dict().items():
            current = source[key].detach()
            if value.shape != current.shape or value.dtype != current.dtype:
                raise ValueError('EMA native tensor differs: '+key)
            # First post-optimizer state is copied. Floating buffers (including
            # BN running statistics) use the same EMA; integer counters are copied.
            if self.updates == 0 or not value.is_floating_point():
                value.copy_(current)
            else:
                value.lerp_(current, 1-c.EMA_DECAY)
        self.updates += 1

    def state(self):
        return dict(policy=c.ema_policy(), updates=self.updates,
                    model={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()})

    def restore(self, state, expected_updates):
        if state['policy'] != c.ema_policy() or state['updates'] != expected_updates:
            raise ValueError('EMA continuation policy/update differs')
        if any(not torch.isfinite(x).all() for x in state['model'].values()):
            raise ValueError('Nonfinite EMA state')
        self.model.load_state_dict(state['model'], strict=True)
        self.updates = state['updates']
