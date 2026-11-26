import torch
import torch.nn as nn
import torch.nn.functional as F

D = 128


def cbr(cin, cout, k, s=1):
    return nn.Sequential(nn.Conv1d(cin, cout, k, s, k // 2), nn.BatchNorm1d(cout), nn.ReLU(inplace=True))


class CSIEncoder(nn.Module):
    """(B, 342, 200) -> h (B, 128). 342 = 3 rx antennas x 114 subcarriers; 200 samples ~ 2 s."""

    def __init__(self, cin=342, d=D):
        super().__init__()
        self.net = nn.Sequential(cbr(cin, 128, 7), cbr(128, 128, 5, 2), cbr(128, 128, 5, 2), cbr(128, d, 3, 2))

    def forward(self, x):
        return self.net(x).mean(-1)


class MMEncoder(nn.Module):
    """Point cloud window (B, 20, 96, 5) + mask -> h (B, 128). Per-frame PointNet, then temporal conv."""

    def __init__(self, d=D):
        super().__init__()
        self.pt = nn.Sequential(nn.Linear(5, 64), nn.ReLU(inplace=True), nn.Linear(64, 128), nn.ReLU(inplace=True))
        self.frame = nn.Sequential(nn.Linear(256, 128), nn.ReLU(inplace=True))
        self.temporal = nn.Sequential(cbr(128, 128, 3), cbr(128, d, 3))

    def frame_features(self, x, m):
        """Encode each frame independently; leading batch and time dimensions are preserved."""
        f = self.pt(x)  # (B,T,P,128)
        mf = m.unsqueeze(-1).float()
        n = mf.sum(2).clamp(min=1.0)
        mean = (f * mf).sum(2) / n
        mx = f.masked_fill(~m.unsqueeze(-1), -1e4).max(2).values
        mx = torch.where(m.any(2, keepdim=True), mx, torch.zeros_like(mx))
        return self.frame(torch.cat([mx, mean], -1))  # (B,T,128)

    def forward(self, xm):
        g = self.frame_features(*xm)
        return self.temporal(g.transpose(1, 2)).mean(-1)


class Model(nn.Module):
    def __init__(self, mod, n_cls=27, d=D, proj_dim=64):
        super().__init__()
        self.enc = CSIEncoder(d=d) if mod == "csi" else MMEncoder(d=d)
        self.cls = nn.Linear(d, n_cls)
        self.proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(inplace=True), nn.Linear(d, proj_dim))

    def forward(self, x):
        h = self.enc(x)
        return h, self.cls(h), self.proj(h)


def supcon_loss(z, y, tau=0.1):
    """Supervised contrastive loss (Khosla et al. 2020, L_out) on L2-normalised projections."""
    with torch.autocast("cuda", enabled=False):
        z = F.normalize(z.float(), dim=1)
        sim = z @ z.t() / tau
        eye = torch.eye(len(y), dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(eye, -1e9)
        logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos = (y[:, None] == y[None, :]) & ~eye
        npos = pos.sum(1)
        keep = npos > 0
        loss = -(logp * pos).sum(1)[keep] / npos[keep]
        return loss.mean()
