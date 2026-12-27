"""Train a cross-light attention head on OK patches only."""
import torch
from torch import nn
from torch.nn import functional as F


class LightHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Linear(dim, 16, bias=False)
        self.key = nn.Linear(dim, 16, bias=False)

    def forward(self, x, quality):
        # x: patches x lights x features. Never attend to the query itself.
        if (quality.max(1).values <= 0).any():
            raise ValueError('No valid exposure')
        q = F.normalize(self.query(x), dim=-1)
        k = F.normalize(self.key(x), dim=-1)
        logits = (q @ k.transpose(1, 2)) * 5 + quality[:, None, :].clamp_min(1e-8).log()
        allowed = (quality[:, None, :] > 0) & ~torch.eye(3, dtype=torch.bool, device=x.device)
        w = logits.masked_fill(~allowed, -1e9).softmax(-1) * allowed
        pooled = ((x + w @ x) * quality[..., None]).sum(1)
        return F.normalize(pooled, dim=-1)


def pack(stack, coverage):
    return (torch.as_tensor(stack, dtype=torch.float32).transpose(0, 1),
            torch.as_tensor(coverage, dtype=torch.float32).T)


def fit(samples, output, steps=80):
    # Learn to recover an exposure-weighted OK target after corrupting one light.
    torch.manual_seed(42)
    x, quality = (torch.cat(items) for items in zip(*samples))
    net = LightHead(x.shape[-1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    target = F.normalize((x * quality[..., None]).sum(1), dim=-1)
    losses = []
    for step in range(steps):
        idx = torch.randint(len(x), (min(256,len(x)),))
        noisy = x[idx].clone()
        noisy[torch.arange(len(idx)), torch.randint(3,(len(idx),))] = x[torch.randint(len(x),(len(idx),)),0]
        loss = 1 - (net(noisy,quality[idx]) * target[idx]).sum(-1).mean()
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    torch.save(dict(dim=x.shape[-1], state=net.state_dict(), seed=42, steps=steps),
               output/'head.pt')
    (output/'loss.csv').write_text('step,loss\n'+''.join(f'{i+1},{v}\n' for i,v in enumerate(losses)))
    return net.eval()
