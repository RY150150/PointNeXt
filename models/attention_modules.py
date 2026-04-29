import torch
import torch.nn as nn


class GeometryPriorEncoder(nn.Module):
    """Compute geometry priors.
    points: [B,N,3], features: [B,N,F] optional -> geo: [B,N,G]
    """
    def __init__(self, k=16):
        super().__init__()
        self.k = k

    def forward(self, points, features=None):
        z = points[..., 2:3]
        zmin = z.min(dim=1, keepdim=True)[0]
        zmax = z.max(dim=1, keepdim=True)[0]
        z_norm = (z - zmin) / (zmax - zmin + 1e-6)
        center_xy = points[..., :2].mean(dim=1, keepdim=True)
        rho = torch.norm(points[..., :2] - center_xy, dim=-1, keepdim=True)
        dmat = torch.cdist(points, points)
        k = min(self.k + 1, dmat.size(-1))
        knn = torch.topk(dmat, k=k, largest=False, dim=-1).values[..., 1:]
        density = 1.0 / (knn.mean(dim=-1, keepdim=True) + 1e-6)
        geo = torch.cat([z_norm, rho, density], dim=-1)
        if features is not None and features.shape[-1] >= 3:
            geo = torch.cat([geo, features[..., :3]], dim=-1)
        return geo


class HeightGeometryAttention(nn.Module):
    def __init__(self, channels, geo_dim=3, hidden=64):
        super().__init__()
        self.ca = nn.Sequential(nn.Linear(channels, max(channels // 4, 8)), nn.ReLU(), nn.Linear(max(channels // 4, 8), channels), nn.Sigmoid())
        self.ga = nn.Sequential(nn.Linear(geo_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1), nn.Sigmoid())

    def forward(self, feat, geo):
        transposed = False
        if feat.dim() == 3 and feat.shape[1] < feat.shape[2]:  # BCN
            feat_bnc = feat.transpose(1, 2)
            transposed = True
        else:
            feat_bnc = feat
        ch = self.ca(feat_bnc.mean(dim=1)).unsqueeze(1)
        pg = self.ga(geo)
        out = feat_bnc * ch * pg + feat_bnc
        return out.transpose(1, 2) if transposed else out


class BoundaryAuxiliaryHead(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.head = nn.Sequential(nn.Conv1d(in_channels, in_channels // 2, 1), nn.ReLU(), nn.Conv1d(in_channels // 2, 1, 1))

    def forward(self, feat):
        if feat.dim()!=3:
            raise ValueError('feat must be 3D')
        if feat.shape[1] > feat.shape[2]:
            feat = feat.transpose(1,2)
        return self.head(feat).squeeze(1)
