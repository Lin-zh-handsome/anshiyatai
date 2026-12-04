"""Frozen conditional TCN with complete known-force integration for any span."""
import torch
from model import ConditionalTCN, STEP_SCALE

def known_force_features(force, current, target):
    dt = target - current
    offsets = torch.arange(1, int(dt.max().item()) + 1, device=force.device)
    valid = offsets[None] <= dt[:, None]
    samples = force[current[:, None] + torch.minimum(offsets[None], dt[:, None])]
    start, end = force[current], force[target]
    mean = ((samples * valid).sum(dim=1) + .5 * (start-end)) / dt
    return torch.stack((start,end,mean),dim=1)

class ExtrapolationTCN(ConditionalTCN):
    """Same learned modules and state_dict; extend only known-load bookkeeping."""
    def forward(self, history, history_idx, force, target):
        previous_gaps = history_idx[:,1:] - history_idx[:,:-1]
        gap = torch.cat((torch.zeros_like(history_idx[:,:1]),previous_gaps),dim=1)
        current = history_idx[:,-1]
        dt = (target-current).unsqueeze(1)/STEP_SCALE
        seq = torch.cat((history,(gap/STEP_SCALE).unsqueeze(2),force[history_idx].unsqueeze(2)),dim=2)
        feature = self.temporal(seq.transpose(1,2)).flatten(1)
        forcing = self.load(known_force_features(force,current,target))
        update = self.rate(torch.cat((feature,self.timestep(dt),forcing),dim=1))
        speed = (history[:,-1]-history[:,-2]) * (STEP_SCALE/previous_gaps[:,-1,None])
        return history[:,-1] + dt*(speed+update)
